import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '0,2,6,7'
from pathlib import Path
import sys
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import random
import logging
from types import MethodType
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from datasets.dataset import SeqDeepFakeDataset
from tools.utils import AverageMeter, NestedTensor

from tools.env import init_dist
import torch.multiprocessing as mp

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from models.configuration import Config
from models import build_model
import math


def generate_part_labels(caps, eos_token_id, pad_token_id, num_parts=5):
    """从序列标签自动生成部位二分类标签.

    Args:
        caps: (B, L) 序列token ids, 包含操纵部位的token
        eos_token_id: EOS token id
        pad_token_id: PAD token id
        num_parts: 部位数量 (默认5)

    Returns:
        part_labels: (B, num_parts) 二值标签, 1表示该部位被操纵, 0表示未被操纵

    假设token id映射:
        0: SOS
        1-5: 5个部位 (eyes, nose, mouth, eyebrows, chin)
        6: EOS
        7: PAD
    """
    B, L = caps.shape
    device = caps.device

    # 初始化为全0
    part_labels = torch.zeros(B, num_parts, dtype=torch.float32, device=device)

    # 遍历每个样本
    for i in range(B):
        for j in range(L):
            token = caps[i, j].item()
            # 如果是部位token (1-5), 标记为1
            if 1 <= token <= num_parts:
                part_labels[i, token - 1] = 1.0
            # 遇到EOS或PAD就停止
            elif token == eos_token_id or token == pad_token_id:
                break

    return part_labels


def setlogger(log_file):
    filehandler = logging.FileHandler(log_file)
    streamhandler = logging.StreamHandler()

    logger = logging.getLogger('')
    logger.setLevel(logging.INFO)
    logger.addHandler(filehandler)
    logger.addHandler(streamhandler)

    def epochInfo(self, set, idx, acc_fixed, acc_adaptive):
        self.info('{set}-{idx:d} epoch | acc_fixed:{acc_fixed:.4f}% | acc_adaptive:{acc_adaptive:.4f}%'.format(
            set=set,
            idx=idx,
            acc_fixed=acc_fixed,
            acc_adaptive=acc_adaptive
        ))

    logger.epochInfo = MethodType(epochInfo, logger)

    return logger


def set_random_seed(seed, deterministic=False):
    """Set random seed.
    Args:
        seed (int): Seed to be used.
        deterministic (bool): Whether to set the deterministic option for
            CUDNN backend, i.e., set `torch.backends.cudnn.deterministic`
            to True and `torch.backends.cudnn.benchmark` to False.
            Default: False.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def cover_aware_focal_loss(logits, targets, pad_token_id, eos_token_id,
                           alpha=0.0, gamma=0.0, k_weight_beta=0.05):
    ce = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=pad_token_id,
        reduction='none',
    ).view_as(targets)

    valid = targets != pad_token_id
    manip_mask = (targets > 0) & (targets != eos_token_id) & valid
    k_steps = manip_mask.sum(dim=1).to(logits.dtype)
    sample_weights = 1.0 + k_weight_beta * (k_steps - 1).clamp(min=0)

    if alpha > 0:
        positions = torch.arange(targets.size(1), device=targets.device, dtype=logits.dtype)
        position_weights = 1.0 + alpha * positions
        token_weights = torch.where(
            manip_mask,
            position_weights.unsqueeze(0).expand_as(ce),
            torch.ones_like(ce),
        )
    else:
        token_weights = torch.ones_like(ce)

    if gamma > 0:
        probs = torch.softmax(logits, dim=-1)
        gather_targets = targets.clamp(min=0)
        pt = probs.gather(-1, gather_targets.unsqueeze(-1)).squeeze(-1).clamp(min=1e-6, max=1.0)
        focal_weights = torch.where(manip_mask, (1.0 - pt) ** gamma, torch.ones_like(ce))
    else:
        focal_weights = torch.ones_like(ce)

    sample_weight_matrix = torch.where(
        manip_mask,
        sample_weights.unsqueeze(1).expand_as(ce),
        torch.ones_like(ce),
    )
    weights = token_weights * focal_weights * sample_weight_matrix
    loss = ce * weights * valid.float()
    return loss.sum() / (weights * valid.float()).sum().clamp(min=1.0)


def mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def preset_model(args, cfg, model, logger, sum_steps):
    param_dicts = [
        {"params": [p for n, p in model.named_parameters(
        ) if "backbone" not in n and p.requires_grad]},
        {
            "params": [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad],
            "lr": cfg.lr_backbone,
        },
    ]         

    optimizer = torch.optim.AdamW(
        param_dicts, lr=cfg.lr, weight_decay=cfg.weight_decay)
        
    if cfg.warmup:
        if getattr(cfg, 'scheduler', 'step') == 'cosine':
            # Warmup + Cosine Annealing: smooth decay, no wasted epochs
            def warmup_cosine_lr(epoch):
                if epoch < cfg.warmup_epochs:
                    return (epoch + 1) / cfg.warmup_epochs
                progress = (epoch - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs)
                return max(0.01, 0.5 * (1 + math.cos(math.pi * progress)))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_cosine_lr)
        else:
            # Warmup + MultiStep decay (original)
            warm_up_with_multistep_lr = lambda epoch: (epoch+1) / cfg.warmup_epochs if epoch < cfg.warmup_epochs else 0.1**len([m for m in cfg.lr_milestones if m <= epoch])
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warm_up_with_multistep_lr)
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, cfg.lr_drop)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(checkpoint['state_dict'])
        model.cuda(args.gpu)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        start_epoch = checkpoint['epoch']
        
        if args.log:
            logger.info(f'Loading model from {args.resume}...')
            logger.info(f'start_epoch: {start_epoch}...')

        optimizer.load_state_dict(checkpoint['optimizer'])
        for state in optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.cuda(args.gpu)

        scheduler.load_state_dict(checkpoint['scheduler'])
    else:
        if args.log:
            logger.info('Create new model')

        model.cuda(args.gpu)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        start_epoch = 0

    return model, optimizer, start_epoch, scheduler

def read_csv(field, file):
    info = pd.read_csv(file)
    image_list = info[field[0]].tolist()
    score_list = info[field[1]].tolist()
    return image_list, score_list



def evalute(cfg, val_dataloader, model):
    # switch model to evaluation mode
    model.eval()
    criterion = torch.nn.CrossEntropyLoss(ignore_index=cfg.PAD_token_id)
    criterion.eval()
    total = len(val_dataloader)
    use_mask = getattr(cfg, 'use_bayar_branch', False) or getattr(cfg, 'use_graph_branch', False)

    with torch.no_grad():
        validation_loss = 0.0

        for steps, batch in enumerate(tqdm(val_dataloader)):
            if use_mask and len(batch) == 5:
                images, masks, caps, cap_masks, node_masks = batch
                node_masks = node_masks.cuda()
            else:
                images, masks, caps, cap_masks = batch[:4]
                node_masks = None

            samples = NestedTensor(images, masks).to(0)
            caps = caps.cuda()
            cap_masks = cap_masks.cuda()

            input_caps = caps[:, :-1]
            pad_token_input_caps = cfg.PAD_token_id*torch.ones_like(input_caps)
            input_caps = torch.where(input_caps==cfg.EOS_token_id, pad_token_input_caps, input_caps)
            input_cap_masks = input_caps==cfg.PAD_token_id

            outputs = model(samples, input_caps, input_cap_masks, node_masks=node_masks)
            loss = criterion(outputs.permute(0, 2, 1), caps[:, 1:])

            validation_loss += loss.item()

        loss = validation_loss / total

    return loss


def create_caption_and_mask(cfg):
    caption_template = cfg.PAD_token_id*torch.ones((1, cfg.max_position_embeddings), dtype=torch.long).cuda()
    mask_template = torch.ones((1, cfg.max_position_embeddings), dtype=torch.bool).cuda()

    caption_template[:, 0] = cfg.SOS_token_id
    mask_template[:, 0] = False

    return caption_template, mask_template


def evalute_transformer(cfg, val_dataloader, model):
    # switch model to evaluation mode
    model.eval()
    use_mask = getattr(cfg, 'use_bayar_branch', False) or getattr(cfg, 'use_graph_branch', False)

    with torch.no_grad():
        running_corrects_fixed = 0.0
        epoch_size_fixed = 0.0

        running_corrects_adaptive = 0.0
        epoch_size_adaptive = 0.0

        for steps, batch in enumerate(tqdm(val_dataloader)):
            if use_mask and len(batch) == 3:
                image, labels, node_masks = batch
                node_masks = node_masks.cuda()
            else:
                image, labels = batch[0], batch[1]
                node_masks = None

            caption, cap_mask = create_caption_and_mask(cfg)
            image, labels = image.cuda(), labels.long().cuda()
            for i in range(cfg.max_position_embeddings - 1):

                predictions = model(image, caption, cap_mask, node_masks=node_masks)
                predictions = predictions[:, i, :]
                predicted_id = torch.argmax(predictions, axis=-1)

                if predicted_id[0] == cfg.EOS_token_id:
                    caption = caption[:, 1:]
                    zero = torch.zeros_like(caption)
                    caption = torch.where(caption==cfg.PAD_token_id, zero, caption)
                    break

                caption[:, i+1] = predicted_id[0]
                cap_mask[:, i+1] = False

            if caption.shape[1] == 6:
                caption = caption[:, 1:]

            running_corrects_fixed += torch.sum(caption.cpu() == labels.data.cpu())
            epoch_size_fixed += image.size(0)*labels.shape[1]

            cmp_len = max(len(torch.where(labels[0]>0)[0]), len(torch.where(caption[0]>0)[0]))
            if cmp_len == 0:
                running_corrects_adaptive += 1
                cmp_len = 1
            else:
                running_corrects_adaptive += torch.sum(caption[:,:cmp_len].cpu() == labels[:,:cmp_len].data.cpu())
            epoch_size_adaptive += image.size(0)*cmp_len

    ACC_fixed =  running_corrects_fixed.double() / epoch_size_fixed
    ACC_adaptive =  running_corrects_adaptive.double() / epoch_size_adaptive

    return ACC_fixed, ACC_adaptive


def train(args, cfg, train_dataloader, train_sampler, val_dataloader, model, summary_writer, logger, log_dir):
    max_epochs = cfg.epochs
    max_iters = len(train_dataloader)
    print("max_epoch:",max_epochs,"max_iters:",max_iters)
    sum_steps = max_epochs*max_iters
    use_mask = getattr(cfg, 'use_bayar_branch', False) or getattr(cfg, 'use_graph_branch', False)

    # Gradient accumulation: simulate larger effective batch size
    # Paper uses 4 GPUs x batch 32 = effective 128
    # accumulation_steps = effective_batch / actual_batch
    accumulation_steps = getattr(cfg, 'accumulation_steps', 1)
    if args.log and accumulation_steps > 1:
        print(f"Gradient accumulation: {accumulation_steps} steps, effective batch = {cfg.batch_size * accumulation_steps}")

    model, optimizer, start_epoch, scheduler = preset_model(args, cfg, model, logger, sum_steps)

    criterion = torch.nn.CrossEntropyLoss(ignore_index = cfg.PAD_token_id).cuda(args.gpu)

    # SMCL contrastive loss (optional)
    use_smcl = getattr(cfg, 'use_smcl', False)
    if use_smcl:
        from models.smcl_loss import SMCLLoss
        smcl_criterion = SMCLLoss(
            temperature=getattr(cfg, 'smcl_temperature', 0.07),
            eos_token_id=cfg.EOS_token_id,
            pad_token_id=cfg.PAD_token_id,
            position_aware=getattr(cfg, 'use_position_aware_smcl', False),
        ).cuda(args.gpu)
        smcl_weight = getattr(cfg, 'smcl_weight', 0.01)
        if args.log:
            smcl_target = 'hidden' if getattr(cfg, 'use_hidden_smcl', False) else 'logits'
            smcl_type = 'position-aware' if getattr(cfg, 'use_position_aware_smcl', False) else 'class-aware'
            logger.info(
                f'SMCL enabled: type={smcl_type}, temperature={smcl_criterion.temperature}, '
                f'weight={smcl_weight}, target={smcl_target}')

    if args.log and getattr(cfg, 'use_cover_focal_loss', False):
        logger.info(
            f'Cover-aware loss enabled: alpha={getattr(cfg, "cover_loss_alpha", 0.0)}, '
            f'gamma={getattr(cfg, "cover_focal_gamma", 0.0)}, '
            f'k_beta={getattr(cfg, "cover_k_weight_beta", 0.05)}')

    # Multi-task learning: part classification
    if args.log and getattr(cfg, 'use_part_cls', False):
        part_cls_weight = getattr(cfg, 'part_cls_weight', 0.1)
        logger.info(
            f'Multi-task learning enabled: part classification auxiliary task, '
            f'weight={part_cls_weight}')

    global_step = start_epoch*len(train_dataloader)
    if args.log:
        logger.info(f'global_step: {global_step}...')

    best_val_acc_fixed = 0        
    best_val_acc_adaptive = 0    
    # print("args.model_save_epoch:",args.model_save_epoch)     #5
    # print("args.val_epoch:",args.val_epoch)  #args.val_epoch: 10
    for current_epoch in range(start_epoch, max_epochs):

        train_sampler.set_epoch(current_epoch)
        loss_logger = AverageMeter()
        # ----------
        #  Training
        # ----------
        current_lr = optimizer.state_dict()['param_groups'][0]['lr']
        if args.log:
            logger.info(f'############# Starting Epoch {current_epoch} | LR: {current_lr} #############')

        model.train()
        criterion.train()

        if args.log:
            train_dataloader = tqdm(train_dataloader, dynamic_ncols=True)

        optimizer.zero_grad()
        for steps, batch in enumerate(train_dataloader):
            current_lr = optimizer.state_dict()['param_groups'][0]['lr']

            if use_mask and len(batch) == 5:
                images, masks, caps, cap_masks, node_masks = batch
                node_masks = node_masks.cuda(args.gpu)
            else:
                images, masks, caps, cap_masks = batch[:4]
                node_masks = None

            samples = NestedTensor(images, masks).to(args.gpu)

            caps = caps.cuda(args.gpu)

            cap_masks = cap_masks.cuda(args.gpu)

            input_caps = caps[:, :-1]
            pad_token_input_caps = cfg.PAD_token_id*torch.ones_like(input_caps)
            input_caps = torch.where(input_caps==cfg.EOS_token_id, pad_token_input_caps, input_caps)
            input_cap_masks = input_caps==cfg.PAD_token_id

            # print(samples.tensors.shape,samples.mask.shape,input_caps.shape,input_cap_masks.shape,node_masks.shape)
            #torch.Size([16, 3, 256, 256]) torch.Size([16, 256, 256]) torch.Size([16, 6]) torch.Size([16, 6]) torch.Size([16, 5, 64, 64])

            # Multi-task learning: part classification
            use_part_cls = getattr(cfg, 'use_part_cls', False)

            if use_part_cls:
                # 需要返回part_logits
                if getattr(cfg, 'use_hidden_smcl', False):
                    outputs, hidden_features, part_logits = model(
                        samples, input_caps, input_cap_masks,
                        node_masks=node_masks, return_hidden=True, return_part_logits=True)
                else:
                    outputs, part_logits = model(
                        samples, input_caps, input_cap_masks,
                        node_masks=node_masks, return_part_logits=True)
                    hidden_features = None
            else:
                # 原有逻辑
                if getattr(cfg, 'use_hidden_smcl', False):
                    outputs, hidden_features = model(
                        samples, input_caps, input_cap_masks,
                        node_masks=node_masks, return_hidden=True)
                else:
                    outputs = model(samples, input_caps, input_cap_masks, node_masks=node_masks)
                    hidden_features = None
                part_logits = None
            # print(outputs.shape) #torch.Size([16, 6, 8])

            if getattr(cfg, 'use_cover_focal_loss', False):
                loss_ce = cover_aware_focal_loss(
                    outputs, caps[:, 1:], cfg.PAD_token_id, cfg.EOS_token_id,
                    alpha=getattr(cfg, 'cover_loss_alpha', 0.0),
                    gamma=getattr(cfg, 'cover_focal_gamma', 0.0),
                    k_weight_beta=getattr(cfg, 'cover_k_weight_beta', 0.05),
                )
            else:
                loss_ce = criterion(outputs.permute(0, 2, 1), caps[:, 1:])

            # Multi-task: part classification loss
            if use_part_cls and part_logits is not None:
                # 从序列标签生成部位标签
                part_labels = generate_part_labels(caps, cfg.EOS_token_id, cfg.PAD_token_id, num_parts=5)
                # 二分类BCE loss
                loss_part = F.binary_cross_entropy_with_logits(part_logits, part_labels)
                part_cls_weight = getattr(cfg, 'part_cls_weight', 0.1)
            else:
                loss_part = None
                part_cls_weight = 0.0

            if use_smcl:
                smcl_features = hidden_features if getattr(cfg, 'use_hidden_smcl', False) else outputs
                loss_smcl = smcl_criterion(smcl_features, caps[:, 1:])
                if use_part_cls and loss_part is not None:
                    loss = (loss_ce + smcl_weight * loss_smcl + part_cls_weight * loss_part) / accumulation_steps
                else:
                    loss = (loss_ce + smcl_weight * loss_smcl) / accumulation_steps
            else:
                if use_part_cls and loss_part is not None:
                    loss = (loss_ce + part_cls_weight * loss_part) / accumulation_steps
                else:
                    loss = loss_ce / accumulation_steps

            if not math.isfinite(loss.item() * accumulation_steps):
                print(f'Loss is {loss.item() * accumulation_steps}, stopping training')
                sys.exit(1)

            loss.backward()

            if (steps + 1) % accumulation_steps == 0 or (steps + 1) == len(train_dataloader):
                if cfg.clip_max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_max_norm)
                optimizer.step()
                optimizer.zero_grad()

            loss_logger.update(loss.item() * accumulation_steps, images.size(0))

            global_step+=1

            #============ tensorboard train log info ============#
            if args.log:
                lossinfo = {
                    'Train_Loss': loss.item() * accumulation_steps,
                    'Train_Loss_avg': loss_logger.avg,
                        }
                for tag, value in lossinfo.items():
                    summary_writer.add_scalar(tag, value, global_step)

                #============ print the train log info ============#
                train_dataloader.set_description(
                    'lr: {lr:.8f} | loss: {loss:.8f} '.format(
                        loss=loss_logger.avg,
                        lr = current_lr
                    )
                )

        scheduler.step(current_epoch)
        #============ train model save ============#
        # print("args.model_save_epoch:",args.model_save_epoch) #args.model_save_epoch: 10
        if args.model_save_epoch is not None:
            if (current_epoch % args.model_save_epoch == 0 and current_epoch != 0):
                if args.log:
                    model_save_path = os.path.join(log_dir, 'snapshots')    
                    mkdir(model_save_path) 
                    torch.save({
                        'epoch': current_epoch+1,
                        'state_dict': model.module.state_dict(),
                        'optimizer' : optimizer.state_dict(),
                        'scheduler' : scheduler.state_dict(),
                        }, os.path.join(model_save_path, "model-{}.pt".format(current_epoch)))
        # ----------
        #  Validation
        # ----------
        # print("args.val_epoch:",args.val_epoch)  #args.val_epoch: 10
        if ((current_epoch+1) % args.val_epoch == 0):
            if args.log:
                model_save_path = os.path.join(log_dir, 'snapshots')    
                mkdir(model_save_path) 
                ACC_fixed, ACC_adaptive = evalute_transformer(cfg, val_dataloader, model.module)

                #============ print the val log info ============#
                logger.epochInfo('Validation', current_epoch, 100*ACC_fixed, 100*ACC_adaptive)
                #============ tensorboard val log info ============#
                valinfo = {
                    'Val_AUC_fixed': 100*ACC_fixed,               
                    'Val_AUC_adaptive': 100*ACC_adaptive,               
                        } 
                for tag, value in valinfo.items():
                    summary_writer.add_scalar(tag, value, current_epoch)
                
                if ACC_fixed >= best_val_acc_fixed:
                    best_val_acc_fixed = ACC_fixed
                    torch.save({
                        'best_val_acc_fixed': best_val_acc_fixed,
                        'best_state_dict_fixed': model.module.state_dict(),
                        }, os.path.join(model_save_path, "best_model_fixed.pt"))

                if ACC_adaptive >= best_val_acc_adaptive:
                    best_val_acc_adaptive = ACC_adaptive
                    torch.save({
                        'best_val_acc_adaptive': best_val_acc_adaptive,
                        'best_state_dict_adaptive': model.module.state_dict(),
                        }, os.path.join(model_save_path, "best_model_adaptive.pt"))


def main_worker(gpu, args, cfg):
    if gpu is not None:
        args.gpu = gpu

    init_dist(args)
    
    log_dir = os.path.join(args.results_dir, cfg.backbone, args.dataset_name, args.log_name)
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, 'log.txt')
    logger = setlogger(log_file)
    
    if args.log:
        summary_writer = SummaryWriter(log_dir)
    else:
        summary_writer = None
    
    if args.log:
        logger.info('******************************')
        logger.info(args)
        logger.info('******************************')
        logger.info(cfg.__dict__)
        logger.info('******************************')

    # model
    model = build_model(cfg)

    # TODO: check its performance
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model).cuda()

    batch_size = cfg.batch_size

    # Determine mask_dir and reverse_prediction from config
    mask_dir = getattr(cfg, 'mask_dir', None)
    use_reverse = getattr(cfg, 'use_reverse_prediction', False)
    use_mask = mask_dir is not None and (getattr(cfg, 'use_bayar_branch', False) or getattr(cfg, 'use_graph_branch', False))

    train_dataset = SeqDeepFakeDataset(
        cfg=cfg,
        mode="train",
        data_root=args.data_dir,
        dataset_name=args.dataset_name,
        mask_dir=mask_dir if use_mask else None,
        use_reverse_prediction=use_reverse,
    )
    val_dataset = SeqDeepFakeDataset(
        cfg=cfg,
        mode="val",
        data_root=args.data_dir,
        dataset_name=args.dataset_name,
        mask_dir=mask_dir if use_mask else None,
        use_reverse_prediction=use_reverse,
    )
    if args.log:
        print('train:',len(train_dataset))
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        train_dataset, num_replicas=args.world_size, rank=args.rank)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=(train_sampler is None), num_workers=4, sampler=train_sampler)
        
    if args.log:
        print('val:',len(val_dataset))
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=True, num_workers=4)
    train(args, cfg, train_dataloader, train_sampler, val_dataloader, model, summary_writer, logger, log_dir)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    arg = parser.add_argument

    arg('--cfg', type=str, default=None, help='path of config json file')
    arg('--results_dir', type=str, default='result')
    arg('--data_dir', type=str, default=None)
    arg('--dataset_name', type=str, default=None)
    arg('--resume', type=str, default=None)
    arg('--log_name', '-l', type=str)

    arg('--model_save_epoch', type=int, default=None)
    arg('--val_epoch', type=int, default=1)
    arg('--manual_seed', type=int, default=777)

    arg('--rank', default=-1, type=int,
                        help='node rank for distributed training')
    arg('--world_size', default=1, type=int,
                        help='world size for distributed training')
    arg('--dist-url', default='tcp://127.0.0.1:23459', type=str,
                        help='url used to set up distributed training')
    arg('--dist-backend', default='nccl', type=str,
                        help='distributed backend')
    arg('--launcher', choices=['none', 'pytorch', 'slurm', 'mpi'], default='none',
                        help='job launcher')

    args = parser.parse_args()
    set_random_seed(args.manual_seed)
    cfg = Config(args.cfg)

    if args.launcher == 'none':
        args.launcher = 'pytorch'
        args.world_size = 1
        main_worker(0, args, cfg)
    else:
        available_gpus = torch.cuda.device_count()
        if args.world_size < 1:
            raise ValueError('--world_size must be at least 1')
        if args.world_size > available_gpus:
            raise ValueError(f'--world_size={args.world_size} exceeds available GPUs={available_gpus}')
        args.ngpus_per_node = args.world_size
        mp.spawn(main_worker, nprocs=args.world_size, args=(args, cfg))
