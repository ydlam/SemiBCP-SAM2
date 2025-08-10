import argparse
from asyncore import write
from decimal import ConversionSyntax
import logging
from multiprocessing import reduction
import os
import random
import shutil
import sys
import time
import pdb
import cv2
import matplotlib.pyplot as plt
import imageio

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from torch.nn.modules.loss import CrossEntropyLoss
from torchvision import transforms
from tqdm import tqdm
from skimage.measure import label

from dataloaders.dataset import (BaseDataSets, RandomGenerator, RandomGenerator2, TwoStreamBatchSampler, ThreeStreamBatchSampler)
from networks.net_factory import BCP_net, net_factory
from utils import losses, ramps, feature_memory, contrastive_losses, val_2d





### sam start
from segment_anything import sam_model_registry
class MedSAM(nn.Module):
    def __init__(
        self,
        image_encoder,
        mask_decoder,
        prompt_encoder,
        predictor,
    ):
        super().__init__()
        self.image_encoder = image_encoder
        self.mask_decoder = mask_decoder
        self.prompt_encoder = prompt_encoder
        self.predictor = predictor
        # freeze prompt encoder
        for param in self.prompt_encoder.parameters():
            param.requires_grad = False
        for param in self.image_encoder.parameters():
            param.requires_grad = False


    def forward(self, image, mask):
        print(image.shape)
        image = torch.cat([image] * 3 ,dim=1)

        original_size = image.shape[-1]

        """
        image = F.interpolate(
            image,
            (self.image_encoder.img_size, self.image_encoder.img_size),
            mode="bilinear",
            align_corners=False,
        )
        """
        self.predictor.set_image_batch(image)
        low_res_masks,_,_ = self.predictor.predict_batch(mask_input_batch=mask, multimask_output=True)
        low_res_masks = torch.tensor(low_res_masks)

        
        ori_res_masks = F.interpolate(
            low_res_masks,
            size=(image.shape[2], image.shape[3]),
            mode="bilinear",
            align_corners=False,
        ).cuda()

        if ori_res_masks.shape[-1] != original_size:
            ori_res_masks = F.interpolate(
                ori_res_masks,
                (original_size, original_size),
                mode="bilinear",
                align_corners=False,
            ).cuda()
        out = ori_res_masks.detach()
        return out
### sam end



parser = argparse.ArgumentParser()
parser.add_argument('--data_path', type=str, default='/home/yanggq/project/semi/data/ACDC', help='Name of Experiment')
parser.add_argument('--root_path', type=str, default='/home/yanggq/project/semi/BCP-sam', help='Name of Experiment')
parser.add_argument('--exp', type=str, default='BCP-sam2_mask', help='experiment_name')
parser.add_argument('--model', type=str, default='BCP-sam2_mask', help='model_name')
parser.add_argument('--sammodel', type=str, default='sam', help='model_name')

parser.add_argument('--pre_iterations', type=int, default=10000, help='maximum epoch number to train')
parser.add_argument('--max_iterations', type=int, default=30000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=16, help='batch_size per gpu')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.01, help='segmentation network learning rate')
parser.add_argument('--patch_size', type=list,  default=[256, 256, 3], help='patch size of network input')
parser.add_argument('--seed', type=int,  default=1337, help='random seed')
parser.add_argument('--num_classes', type=int,  default=4, help='output channel of network')
# label and unlabel
parser.add_argument('--labeled_bs', type=int, default=8, help='labeled_batch_size per gpu')
parser.add_argument('--labelnum', type=int, default=7, help='labeled data')
parser.add_argument('--u_weight', type=float, default=0.5, help='weight of unlabeled pixels')
# costs
parser.add_argument('--gpu', type=str,  default='0', help='GPU to use')
parser.add_argument('--consistency', type=float, default=0.1, help='consistency')
parser.add_argument('--consistency_rampup', type=float, default=200.0, help='consistency_rampup')
parser.add_argument('--magnitude', type=float,  default='6.0', help='magnitude')
parser.add_argument('--s_param', type=int,  default=6, help='multinum of random masks')


# sam
parser.add_argument("--sam_model_type", type=str, default="vit_b")
parser.add_argument("--sam_checkpoint", type=str, default="/home/yanggq/project/semi/BCP-sam/code/work_dir/SAM/sam_vit_b_01ec64.pth")


args = parser.parse_args()

dice_loss = losses.DiceLoss(n_classes=4)

def load_net(net, path):
    state = torch.load(str(path))
    net.load_state_dict(state['net'])

def load_net_opt(net, optimizer, path):
    state = torch.load(str(path))
    net.load_state_dict(state['net'])
    optimizer.load_state_dict(state['opt'])

def save_net_opt(net, optimizer, path):
    state = {
        'net':net.state_dict(),
        'opt':optimizer.state_dict(),
    }
    torch.save(state, str(path))

def get_ACDC_LargestCC(segmentation):
    class_list = []
    for i in range(1, 4):
        temp_prob = segmentation == i * torch.ones_like(segmentation)
        temp_prob = temp_prob.detach().cpu().numpy()
        labels = label(temp_prob)
        # -- with 'try'
        assert(labels.max() != 0)  # assume at least 1 CC
        largestCC = labels == np.argmax(np.bincount(labels.flat)[1:])+1
        class_list.append(largestCC * i)
    acdc_largestCC = class_list[0] + class_list[1] + class_list[2]
    return torch.from_numpy(acdc_largestCC).cuda()

def get_ACDC_2DLargestCC(segmentation):
    batch_list = []
    N = segmentation.shape[0]
    for i in range(0, N):
        class_list = []
        for c in range(1, 4):
            temp_seg = segmentation[i] #== c *  torch.ones_like(segmentation[i])
            temp_prob = torch.zeros_like(temp_seg)
            temp_prob[temp_seg == c] = 1
            temp_prob = temp_prob.detach().cpu().numpy()
            labels = label(temp_prob)          
            if labels.max() != 0:
                largestCC = labels == np.argmax(np.bincount(labels.flat)[1:])+1
                class_list.append(largestCC * c)
            else:
                class_list.append(temp_prob)
        
        n_batch = class_list[0] + class_list[1] + class_list[2]
        batch_list.append(n_batch)

    return torch.Tensor(batch_list).cuda()
    

def get_ACDC_masks(output, nms=0):
    probs = F.softmax(output, dim=1)
    _, probs = torch.max(probs, dim=1)
    if nms == 1:
        probs = get_ACDC_2DLargestCC(probs)      
    return probs

def get_current_consistency_weight(epoch):
    # Consistency ramp-up from https://arxiv.org/abs/1610.02242
    return 5* args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)

def update_model_ema(model, ema_model, alpha):
    model_state = model.state_dict()
    model_ema_state = ema_model.state_dict()
    new_dict = {}
    for key in model_state:
        new_dict[key] = alpha * model_ema_state[key] + (1 - alpha) * model_state[key]
    ema_model.load_state_dict(new_dict)

def generate_mask(img):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y).cuda()
    mask = torch.ones(img_x, img_y).cuda()
    patch_x, patch_y = int(img_x*2/3), int(img_y*2/3)
    w = np.random.randint(0, img_x - patch_x)
    h = np.random.randint(0, img_y - patch_y)
    mask[w:w+patch_x, h:h+patch_y] = 0
    loss_mask[:, w:w+patch_x, h:h+patch_y] = 0
    return mask.long(), loss_mask.long()


def get_mask_ul(output):

    # 对输出进行 softmax，得到每个像素的概率分布
    # 对输出进行 softmax，得到每个像素的概率分布
    probabilities = F.softmax(output, dim=1)
    


    batch_size, ch, height, width = probabilities.shape[0], probabilities.shape[1], probabilities.shape[2], probabilities.shape[3]
    # 计算置信度图，取每个像素的最大类别概率
    confidence_maps, _ = torch.max(probabilities, dim=1)  # 维度变为 [2, 224, 224]
    
    # 将置信度图转换为 NumPy 数组并去除批次维度
    confidence_maps_np = confidence_maps.detach().cpu().numpy()

    # 初始化存储每个数据的置信度
    masks_results = []

    # 遍历每个图像的置信度图
    for index in range(batch_size):
        confidence_map = confidence_maps_np[index]

        # 定义块大小和目标区域大小
        block_size = 16
        target_size = 160
        original_height, original_width = confidence_map.shape

        # 计算置信度块的大小
        blocks_per_row = original_height // block_size
        blocks_per_col = original_width // block_size

        # 初始化一个块级置信度矩阵
        block_confidences = np.zeros((blocks_per_row, blocks_per_col))

        # 计算每个块的平均置信度
        for i in range(blocks_per_row):
            for j in range(blocks_per_col):
                block = confidence_map[i*block_size:(i+1)*block_size, j*block_size:(j+1)*block_size]
                block_confidences[i, j] = np.mean(block)

        # 定义目标区域的块大小
        target_blocks = target_size // block_size

        # 找到具有最大置信度的160x160区域
        min_confidence = np.inf
        best_region = None

        for i in range(blocks_per_row - target_blocks + 1):
            for j in range(blocks_per_col - target_blocks + 1):
                region_confidence = np.sum(block_confidences[i:i+target_blocks, j:j+target_blocks])
                if region_confidence < min_confidence:
                    min_confidence = region_confidence
                    best_region = (i, j)
        # 存储当前图像的最大置信度区域和掩码
        """mask = np.ones_like(confidence_map)
        if best_region:
            i, j = best_region
            mask[i*block_size:(i+target_blocks)*block_size, j*block_size:(j+target_blocks)*block_size] = 0
        masks_results.append(mask)"""

        mask = np.ones_like(confidence_map)
        if best_region:
            i, j = best_region
            mask[i*block_size:(i+target_blocks)*block_size, j*block_size:(j+target_blocks)*block_size] = 0
        masks_results.append(mask)

    return torch.from_numpy(np.array(masks_results)).cuda(), torch.from_numpy(np.array(masks_results)).cuda()


def get_mask(output):

    # 对输出进行 softmax，得到每个像素的概率分布
    # 对输出进行 softmax，得到每个像素的概率分布
    probabilities = F.softmax(output, dim=1)
    


    batch_size, ch, height, width = probabilities.shape[0], probabilities.shape[1], probabilities.shape[2], probabilities.shape[3]
    # 计算置信度图，取每个像素的最大类别概率
    confidence_maps, _ = torch.max(probabilities, dim=1)  # 维度变为 [2, 224, 224]
    
    # 将置信度图转换为 NumPy 数组并去除批次维度
    confidence_maps_np = confidence_maps.detach().cpu().numpy()

    # 初始化存储每个数据的置信度
    masks_results = []

    # 遍历每个图像的置信度图
    for index in range(batch_size):
        confidence_map = confidence_maps_np[index]

        # 定义块大小和目标区域大小
        block_size = 16
        target_size = 160
        original_height, original_width = confidence_map.shape

        # 计算置信度块的大小
        blocks_per_row = original_height // block_size
        blocks_per_col = original_width // block_size

        # 初始化一个块级置信度矩阵
        block_confidences = np.zeros((blocks_per_row, blocks_per_col))

        # 计算每个块的平均置信度
        for i in range(blocks_per_row):
            for j in range(blocks_per_col):
                block = confidence_map[i*block_size:(i+1)*block_size, j*block_size:(j+1)*block_size]
                block_confidences[i, j] = np.mean(block)

        # 定义目标区域的块大小
        target_blocks = target_size // block_size

        # 找到具有最大置信度的160x160区域
        min_confidence = np.inf
        best_region = None

        for i in range(blocks_per_row - target_blocks + 1):
            for j in range(blocks_per_col - target_blocks + 1):
                region_confidence = np.sum(block_confidences[i:i+target_blocks, j:j+target_blocks])
                if region_confidence < min_confidence:
                    min_confidence = region_confidence
                    best_region = (i, j)
        # 存储当前图像的最大置信度区域和掩码
        """mask = np.ones_like(confidence_map)
        if best_region:
            i, j = best_region
            mask[i*block_size:(i+target_blocks)*block_size, j*block_size:(j+target_blocks)*block_size] = 0
        masks_results.append(mask)"""

        mask = np.zeros_like(confidence_map)
        if best_region:
            i, j = best_region
            mask[i*block_size:(i+target_blocks)*block_size, j*block_size:(j+target_blocks)*block_size] = 1
        masks_results.append(mask)

    return torch.from_numpy(np.array(masks_results)).cuda(), torch.from_numpy(np.array(masks_results)).cuda()




def random_mask(img, shrink_param=3):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y).cuda()
    x_split, y_split = int(img_x / shrink_param), int(img_y / shrink_param)
    patch_x, patch_y = int(img_x*2/(3*shrink_param)), int(img_y*2/(3*shrink_param))
    mask = torch.ones(img_x, img_y).cuda()
    for x_s in range(shrink_param):
        for y_s in range(shrink_param):
            w = np.random.randint(x_s*x_split, (x_s+1)*x_split-patch_x)
            h = np.random.randint(y_s*y_split, (y_s+1)*y_split-patch_y)
            mask[w:w+patch_x, h:h+patch_y] = 0
            loss_mask[:, w:w+patch_x, h:h+patch_y] = 0
    return mask.long(), loss_mask.long()

def contact_mask(img):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y).cuda()
    mask = torch.ones(img_x, img_y).cuda()
    patch_y = int(img_y *4/9)
    h = np.random.randint(0, img_y-patch_y)
    mask[h:h+patch_y, :] = 0
    loss_mask[:, h:h+patch_y, :] = 0
    return mask.long(), loss_mask.long()


def mix_loss(output, img_l, patch_l, mask, l_weight=1.0, u_weight=0.5, unlab=False):
    CE = nn.CrossEntropyLoss(reduction='none')
    img_l, patch_l = img_l.type(torch.int64), patch_l.type(torch.int64)
    output_soft = F.softmax(output, dim=1)
    image_weight, patch_weight = l_weight, u_weight
    if unlab:
        image_weight, patch_weight = u_weight, l_weight
    patch_mask = 1 - mask
    loss_dice = dice_loss(output_soft, img_l.unsqueeze(1), mask.unsqueeze(1)) * image_weight
    loss_dice += dice_loss(output_soft, patch_l.unsqueeze(1), patch_mask.unsqueeze(1)) * patch_weight
    loss_ce = image_weight * (CE(output, img_l) * mask).sum() / (mask.sum() + 1e-16) 
    loss_ce += patch_weight * (CE(output, patch_l) * patch_mask).sum() / (patch_mask.sum() + 1e-16)#loss = loss_ce
    return loss_dice, loss_ce

def sam_loss(output, img_p):
    criterion = nn.CrossEntropyLoss()
    output_soft = F.softmax(output, dim=1)
    img_soft = torch.argmax(torch.softmax(img_p, dim=1), dim=1)

    loss_dice = dice_loss(output_soft, img_soft.unsqueeze(1))
    loss_ce =  criterion(output, img_soft)

    return loss_dice,loss_ce


def patients_to_slices(dataset, patiens_num):
    ref_dict = None
    if "ACDC" in dataset:
        ref_dict = {"1": 32, "3": 68, "7": 136,
                    "14": 256, "21": 396, "28": 512, "35": 664, "70": 1312}
    elif "Prostate":
        ref_dict = {"2": 27, "4": 53, "8": 120,
                    "12": 179, "16": 256, "21": 312, "42": 623}
    else:
        print("Error")
    return ref_dict[str(patiens_num)]

def pre_train(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    max_iterations = args.pre_iterations
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    pre_trained_model = os.path.join(pre_snapshot_path,'{}_best_model.pth'.format(args.model))
    labeled_sub_bs, unlabeled_sub_bs = int(args.labeled_bs/2), int((args.batch_size-args.labeled_bs) / 2)
    

    ### sam start
    from sam2.build_sam import build_sam2
    checkpoint = "./checkpoints/sam2_hiera_large.pt"
    model_cfg = "sam2_hiera_l.yaml"
    sam_model = build_sam2(model_cfg, checkpoint)
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    predictor = SAM2ImagePredictor(sam_model)
    medsam_model = MedSAM(
        image_encoder=sam_model.image_encoder,
        mask_decoder=sam_model.sam_mask_decoder,
        prompt_encoder=sam_model.sam_prompt_encoder,
        predictor=predictor,
    ).cuda()
    # freeze weights in the image_encoder
    for name, param in medsam_model.named_parameters():
        if param.requires_grad and "image_encoder" in name or "iou" in name:
            param.requires_grad = False
        #else:
        #    param.requires_grad = True
        # param.requires_grad = True
            
    ### sam end

    model = BCP_net(in_chns=1, class_num=num_classes)

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    db_train = BaseDataSets(base_dir=args.data_path,
                            split="train",
                            num=None,
                            transform=transforms.Compose([RandomGenerator(args.patch_size)]))
    db_val = BaseDataSets(base_dir=args.data_path, split="val")
    total_slices = len(db_train)
    labeled_slice = patients_to_slices(args.data_path,args.labelnum)
    print("Total slices is: {}, labeled slices is:{}".format(total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch_size, args.batch_size-args.labeled_bs)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)

    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)

    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

    ### sam optimizer
    optimizer_sam = optim.SGD(medsam_model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)


    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("Start pre_training")
    logging.info("{} iterations per epoch".format(len(trainloader)))
    
    medsam_model.train()
    model.train()

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = 0.0
    best_hd = 100
    iterator = tqdm(range(max_epoch), ncols=70)
    for _ in iterator:
        for _, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

            img_a, img_b = volume_batch[:labeled_sub_bs], volume_batch[labeled_sub_bs:args.labeled_bs]
            lab_a, lab_b = label_batch[:labeled_sub_bs], label_batch[labeled_sub_bs:args.labeled_bs]
            img_mask, loss_mask = generate_mask(img_a)
            gt_mixl = lab_a * img_mask + lab_b * (1 - img_mask)

            #-- original
            net_input = img_a * img_mask + img_b * (1 - img_mask)
            out_mixl = model(net_input)

            # sam output
            out_mask = torch.argmax(torch.softmax(out_mixl, dim=1), dim=1).unsqueeze(1)
            out_sam = medsam_model(net_input,out_mask)

            loss_sam_dice, loss_sam_ce = sam_loss(out_sam, out_mixl)


            loss_dice, loss_ce = mix_loss(out_mixl, lab_a, lab_b, loss_mask, u_weight=1.0, unlab=True)

            loss = (loss_dice + loss_ce) / 2         

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            ###  sam optimizer
            loss_sam = (loss_sam_dice + loss_sam_ce) / 2 
            optimizer_sam.zero_grad()
            loss_sam.requires_grad_(True)
            loss_sam.backward()
            optimizer_sam.step()



            iter_num += 1

            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/mix_dice', loss_dice, iter_num)
            writer.add_scalar('info/mix_ce', loss_ce, iter_num)     

            logging.info('iteration %d: loss: %f, mix_dice: %f, mix_ce: %f'%(iter_num, loss, loss_dice, loss_ce))
                
            if iter_num % 20 == 0:
                image = net_input[1, 0:1, :, :]
                writer.add_image('pre_train/Mixed_Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(out_mixl, dim=1), dim=1, keepdim=True)
                writer.add_image('pre_train/Mixed_Prediction', outputs[1, ...] * 50, iter_num)
                labs = gt_mixl[1, ...].unsqueeze(0) * 50
                writer.add_image('pre_train/Mixed_GroundTruth', labs, iter_num)

            if iter_num > 0 and iter_num % 200 == 0:
                medsam_model.eval()
                model.eval()
                metric_list = 0.0
                for _, sampled_batch in enumerate(valloader):
                    metric_i = val_2d.test_single_volume(sampled_batch["image"], sampled_batch["label"], model, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                for class_i in range(num_classes-1):
                    writer.add_scalar('info/val_{}_dice'.format(class_i+1), metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/val_{}_hd95'.format(class_i+1), metric_list[class_i, 1], iter_num)

                performance = np.mean(metric_list, axis=0)[0]
                writer.add_scalar('info/val_mean_dice', performance, iter_num)

                if performance > best_performance:
                    best_performance = performance
                    save_mode_path = os.path.join(snapshot_path, 'iter_{}_dice_{}.pth'.format(iter_num, round(best_performance, 4)))
                    save_best_path = os.path.join(snapshot_path,'{}_best_model.pth'.format(args.model))
                    save_bestsam_path = os.path.join(snapshot_path,'{}_bestsam_model.pth'.format(args.model))
                    save_net_opt(model, optimizer, save_mode_path)
                    save_net_opt(model, optimizer, save_best_path)
                    save_net_opt(medsam_model, optimizer_sam, save_bestsam_path)


                logging.info('iteration %d : mean_dice : %f' % (iter_num, performance))
                model.train()
                medsam_model.train()

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()

def self_train(args ,pre_snapshot_path, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    max_iterations = args.max_iterations
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    pre_trained_model = os.path.join(pre_snapshot_path,'{}_best_model.pth'.format(args.model))
    sam_trained_path = os.path.join(pre_snapshot_path,'{}_bestsam_model.pth'.format(args.model))
                   

    labeled_sub_bs, unlabeled_sub_bs = int(args.labeled_bs/2), int((args.batch_size-args.labeled_bs) / 2)
     
    model = BCP_net(in_chns=1, class_num=num_classes)
    ema_model = BCP_net(in_chns=1, class_num=num_classes, ema=True)

    ### sam start
    #sam_model = sam_model_registry[args.sam_model_type](checkpoint=args.sam_checkpoint)
    from sam2.build_sam import build_sam2
    checkpoint = "./checkpoints/sam2_hiera_large.pt"
    model_cfg = "sam2_hiera_b+.yaml"
    sam_model = build_sam2(model_cfg, checkpoint)
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    predictor = SAM2ImagePredictor(sam_model)
    medsam_model = MedSAM(
        image_encoder=sam_model.image_encoder,
        mask_decoder=sam_model.sam_mask_decoder,
        prompt_encoder=sam_model.sam_prompt_encoder,
        predictor=predictor,
    ).cuda()
    # freeze weights in the image_encoder
    #for name, param in medsam_model.named_parameters():
    #    if param.requires_grad and "image_encoder" in name or "iou" in name:
    #        param.requires_grad = False
        #else:
        #    param.requires_grad = True
        # param.requires_grad = True
            
    ### sam end


    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    db_train = BaseDataSets(base_dir=args.data_path,
                            split="train",
                            num=None,
                            transform=transforms.Compose([RandomGenerator2(args.patch_size)]))
    db_val = BaseDataSets(base_dir=args.data_path, split="val")
    total_slices = len(db_train)
    labeled_slice = patients_to_slices(args.data_path,args.labelnum)
    print("Total slices is: {}, labeled slices is:{}".format(total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch_size, args.batch_size-args.labeled_bs)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)

    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)

    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

    load_net(ema_model, pre_trained_model)
    load_net_opt(model, optimizer, pre_trained_model)

    ### sam optimizer
    optimizer_sam = optim.SGD(medsam_model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    load_net_opt(medsam_model, optimizer_sam, sam_trained_path)


    logging.info("Loaded from {}".format(pre_trained_model))

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("Start self_training")
    logging.info("{} iterations per epoch".format(len(trainloader)))

    model.train()
    ema_model.train()
    medsam_model.train()

    ce_loss = CrossEntropyLoss()

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = 0.0
    best_hd = 100
    iterator = tqdm(range(max_epoch), ncols=70)
    for _ in iterator:
        for _, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

            img_a, img_b = volume_batch[:labeled_sub_bs], volume_batch[labeled_sub_bs:args.labeled_bs]
            uimg_a, uimg_b = volume_batch[args.labeled_bs:args.labeled_bs + unlabeled_sub_bs], volume_batch[args.labeled_bs + unlabeled_sub_bs:]
            ulab_a, ulab_b = label_batch[args.labeled_bs:args.labeled_bs + unlabeled_sub_bs], label_batch[args.labeled_bs + unlabeled_sub_bs:]
            lab_a, lab_b = label_batch[:labeled_sub_bs], label_batch[labeled_sub_bs:args.labeled_bs]
            with torch.no_grad():
                pre_a = ema_model(uimg_a)
                pre_b = ema_model(uimg_b)
                plab_a = get_ACDC_masks(pre_a, nms=1)
                plab_b = get_ACDC_masks(pre_b, nms=1)
                img_mask, loss_mask = get_mask_ul(pre_a)
                img_mask_b, loss_mask_b = get_mask(pre_b)

                unl_label = ulab_a * img_mask + lab_a * (1 - img_mask)
                l_label = lab_b * img_mask + ulab_b * (1 - img_mask)
            consistency_weight = get_current_consistency_weight(iter_num//150)

            net_input_unl = uimg_a * img_mask.unsqueeze(1) + img_a * (1 - img_mask).unsqueeze(1)
            net_input_l = img_b * img_mask_b.unsqueeze(1) + uimg_b * (1 - img_mask_b).unsqueeze(1)
            out_unl = model(net_input_unl)
            out_l = model(net_input_l)


             # sam output
            out_unl_mask = torch.argmax(torch.softmax(out_unl, dim=1), dim=1).unsqueeze(1)
            out_l_mask = torch.argmax(torch.softmax(out_l, dim=1), dim=1).unsqueeze(1)

            out_unl_sam = medsam_model(net_input_unl,out_unl_mask)
            out_l_sam = medsam_model(net_input_l,out_l_mask)

            loss_unl_sam_dice, loss_unl_sam_ce = sam_loss(out_unl_sam, out_unl)
            loss_u_sam_dice, loss_u_sam_ce = sam_loss(out_l_sam, out_l)




            unl_dice, unl_ce = mix_loss(out_unl, plab_a, lab_a, loss_mask, u_weight=args.u_weight, unlab=True)
            l_dice, l_ce = mix_loss(out_l, lab_b, plab_b, loss_mask_b, u_weight=args.u_weight)


            loss_ce = unl_ce + l_ce
            loss_dice = unl_dice + l_dice

            loss = (loss_dice + loss_ce) / 2            

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            ###  sam optimizer
            loss_sam_ce = loss_unl_sam_ce + loss_u_sam_ce
            loss_sam_dice = loss_unl_sam_dice + loss_u_sam_dice
            loss_sam = (loss_sam_ce + loss_sam_dice) / 2 

            optimizer_sam.zero_grad()
            loss_sam.requires_grad_(True)

            loss_sam.backward()
            optimizer_sam.step()


            iter_num += 1
            update_model_ema(model, ema_model, 0.99)

            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/mix_dice', loss_dice, iter_num)
            writer.add_scalar('info/mix_ce', loss_ce, iter_num)
            writer.add_scalar('info/sam_loss', loss_sam, iter_num)

            writer.add_scalar('info/consistency_weight', consistency_weight, iter_num)     

            logging.info('iteration %d: loss: %f, mix_dice: %f, mix_ce: %f'%(iter_num, loss, loss_dice, loss_ce))
                
            if iter_num % 20 == 0:
                image = net_input_unl[1, 0:1, :, :]
                writer.add_image('train/Un_Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(out_unl, dim=1), dim=1, keepdim=True)
                writer.add_image('train/Un_Prediction', outputs[1, ...] * 50, iter_num)
                labs = unl_label[1, ...].unsqueeze(0) * 50
                writer.add_image('train/Un_GroundTruth', labs, iter_num)

                image_l = net_input_l[1, 0:1, :, :]
                writer.add_image('train/L_Image', image_l, iter_num)
                outputs_l = torch.argmax(torch.softmax(out_l, dim=1), dim=1, keepdim=True)
                writer.add_image('train/L_Prediction', outputs_l[1, ...] * 50, iter_num)
                labs_l = l_label[1, ...].unsqueeze(0) * 50
                writer.add_image('train/L_GroundTruth', labs_l, iter_num)

            if iter_num > 0 and iter_num % 200 == 0:
                model.eval()
                metric_list = 0.0
                for _, sampled_batch in enumerate(valloader):
                    metric_i = val_2d.test_single_volume(sampled_batch["image"], sampled_batch["label"], model, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                for class_i in range(num_classes-1):
                    writer.add_scalar('info/val_{}_dice'.format(class_i+1), metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/val_{}_hd95'.format(class_i+1), metric_list[class_i, 1], iter_num)

                performance = np.mean(metric_list, axis=0)[0]
                writer.add_scalar('info/val_mean_dice', performance, iter_num)

                if performance > best_performance:
                    best_performance = performance
                    save_mode_path = os.path.join(snapshot_path, 'iter_{}_dice_{}.pth'.format(iter_num, round(best_performance, 4)))
                    save_best_path = os.path.join(snapshot_path,'{}_best_model.pth'.format(args.model))
                    save_bestsam_path = os.path.join(snapshot_path,'{}_bestsam_model.pth'.format(args.model))
                    torch.save(model.state_dict(), save_mode_path)
                    torch.save(model.state_dict(), save_best_path)
                    torch.save(medsam_model.state_dict(), save_bestsam_path)


                logging.info('iteration %d : mean_dice : %f' % (iter_num, performance))
                model.train()

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()


if __name__ == "__main__":
    if args.deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)

    # -- path to save models
    pre_snapshot_path = "{}/code/model/BCP/ACDC_{}_{}_labeled/pre_train".format(args.root_path, args.exp, args.labelnum)
    self_snapshot_path = "{}/code/model/BCP/ACDC_{}_{}_labeled/self_train".format(args.root_path, args.exp, args.labelnum)

    for snapshot_path in [pre_snapshot_path, self_snapshot_path]:
        if not os.path.exists(snapshot_path):
            os.makedirs(snapshot_path)
    shutil.copy('{}/code/ACDC_BCP_train.py'.format(args.root_path), self_snapshot_path)


    #Pre_train
    logging.basicConfig(filename=pre_snapshot_path+"/log.txt", level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    #pre_train(args, pre_snapshot_path)

    #Self_train
    logging.basicConfig(filename=self_snapshot_path+"/log.txt", level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    self_train(args, pre_snapshot_path, self_snapshot_path)

    


