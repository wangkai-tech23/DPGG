import os
from pathlib import Path
import sys
import argparse
import torch
import numpy as np
import random
import logging
from types import MethodType
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
from tools.env import init_dist
import torch.multiprocessing as mp
from tqdm import tqdm
sys.path.append(str(Path(__file__).resolve().parents[1]))
from models import build_model
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

def setlogger(log_file):
    filehandler = logging.FileHandler(log_file)
    streamhandler = logging.StreamHandler()

    logger = logging.getLogger('')
    logger.setLevel(logging.INFO)
    logger.addHandler(filehandler)
    logger.addHandler(streamhandler)

    def test_acc(self, acc):
        self.info('acc:{acc:.4f}%'.format(
            acc=acc
        ))

    logger.test_acc = MethodType(test_acc, logger)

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


def mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok = True)


def preset_model(args, cfg, model, logger, test_type):
    if args.ckpt is not None:
        checkpoint_dir = os.path.join(args.results_dir, cfg.backbone, args.dataset_name, args.log_name, 'snapshots', args.ckpt)
    elif test_type == 'fixed':
        checkpoint_dir = os.path.join(args.results_dir, cfg.backbone, args.dataset_name, args.log_name, 'snapshots', 'best_model_fixed.pt')
    elif test_type == 'adaptive':
        checkpoint_dir = os.path.join(args.results_dir, cfg.backbone, args.dataset_name, args.log_name, 'snapshots', 'best_model_adaptive.pt')
        
    checkpoint = torch.load(checkpoint_dir, map_location='cpu')

    # Support both best-model format (best_state_dict_*) and epoch format (state_dict)
    if args.ckpt is not None:
        state_dict = checkpoint.get('state_dict', checkpoint['best_state_dict_fixed'])
        best_val_acc = None
    elif test_type == 'fixed':
        state_dict = checkpoint.get('best_state_dict_fixed', checkpoint.get('state_dict'))
        best_val_acc = checkpoint.get('best_val_acc_fixed', checkpoint.get('epoch', None))
    elif test_type == 'adaptive':
        state_dict = checkpoint.get('best_state_dict_adaptive', checkpoint.get('state_dict'))
        best_val_acc = checkpoint.get('best_val_acc_adaptive', checkpoint.get('epoch', None))

    model.load_state_dict(state_dict)
    model.cuda(args.gpu)
    
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)

    if args.log:
        logger.info(f'Loading model from {checkpoint_dir}...')
        logger.info(f'best_val_acc: {best_val_acc}...')

    return model


def read_csv(field, file):
    info = pd.read_csv(file)
    image_list = info[field[0]].tolist()
    score_list = info[field[1]].tolist()
    return image_list, score_list


def create_caption_and_mask(cfg):
    caption_template = cfg.PAD_token_id*torch.ones((1, cfg.max_position_embeddings), dtype=torch.long).cuda()
    mask_template = torch.ones((1, cfg.max_position_embeddings), dtype=torch.bool).cuda()

    caption_template[:, 0] = cfg.SOS_token_id
    mask_template[:, 0] = False

    return caption_template, mask_template


def evalute_transformer(cfg, val_dataloader, model, test_type):
    """Autoregressive evaluation with extended covering-effect metrics.

    Beyond the original token-level fixed/adaptive accuracy, when test_type='fixed'
    we additionally compute (论文用于支撑 covering effect 的指标):

      - First-step acc by K (K=2..5): 在不同覆盖深度下首步识别能力
      - Set Acc / Set IoU:           顺序无关的部位识别能力
      - Top-2 first-step acc:        bottom-line 不严格的首步识别 (overall + by K)

    All extra stats are aggregated per-sample inside the existing eval loop, so
    there is **no extra forward pass** — running cost is unchanged. Top-2 needs
    the logits of the first decoding step, which we cache during the autoregressive
    loop (see `first_step_logits` below).
    """
    model.eval()
    use_mask = getattr(cfg, 'use_bayar_branch', False) or getattr(cfg, 'use_graph_branch', False)
    use_reverse = getattr(cfg, 'use_reverse_prediction', False)

    with torch.no_grad():
        running_corrects = 0.0
        epoch_size = 0.0

        # ---- existing aggregates ----
        first_step_correct = 0
        first_step_total = 0

        # ---- new: first-step acc by K (top-1) ----
        first_step_correct_by_K = {k: 0 for k in range(6)}
        first_step_total_by_K = {k: 0 for k in range(6)}

        # ---- new: top-2 first-step acc (overall + by K) ----
        top2_first_step_correct = 0
        top2_first_step_total = 0
        top2_first_step_correct_by_K = {k: 0 for k in range(6)}
        top2_first_step_total_by_K = {k: 0 for k in range(6)}

        # ---- new: set-level metrics (order-agnostic) ----
        set_exact_match = 0           # pred set == gt set
        set_iou_sum = 0.0             # sum of |∩| / |∪|
        set_total = 0

        for steps, batch in enumerate(tqdm(val_dataloader)):
            if use_mask and len(batch) == 3:
                image, labels, node_masks = batch
                node_masks = node_masks.cuda()
            else:
                image, labels = batch[0], batch[1]
                node_masks = None

            caption, cap_mask = create_caption_and_mask(cfg)
            image, labels = image.cuda(), labels.long().cuda()

            # Cache logits at every decoding iteration before EOS.
            # We need iteration i=K-1's logits for the "first-step" (= most
            # covered) under use_reverse=True (where labels[K-1] is the
            # chronologically earliest, most-covered step). K varies per sample,
            # so we cache them all then look up the right one after the loop.
            iter_logits = []

            for i in range(cfg.max_position_embeddings - 1):

                predictions = model(image, caption, cap_mask, node_masks=node_masks)
                predictions = predictions[:, i, :]

                iter_logits.append(predictions.detach().clone())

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

            if test_type == 'fixed':
                running_corrects += torch.sum(caption.cpu() == labels.data.cpu())
                epoch_size += image.size(0)*labels.shape[1]

                K = int((labels[0] > 0).sum().item())

                # ---- existing: top-1 first-step acc ----
                # In reverse mode, labels[K-1] is the chronologically earliest
                # (most covered) step. In forward mode it's labels[0].
                if K > 0:
                    first_step_idx = K - 1 if use_reverse else 0
                    pred_first = caption[0, first_step_idx].cpu()
                    gt_first = labels[0, first_step_idx].cpu()
                    is_correct = pred_first == gt_first
                    if is_correct:
                        first_step_correct += 1
                    first_step_total += 1

                    # ---- new: first-step acc by K ----
                    first_step_total_by_K[K] += 1
                    if is_correct:
                        first_step_correct_by_K[K] += 1

                    # ---- new: top-2 first-step acc ----
                    # Need the logits that produced caption[first_step_idx]:
                    # caption[i] was emitted at iteration i (after slicing the
                    # leading SOS), so iter_logits[first_step_idx] is the right
                    # logit. This is well-defined as long as the autoregressive
                    # loop didn't break before reaching that position; for K>=1
                    # samples the model must emit at least K tokens before EOS
                    # to have any chance at correctness, so iter_logits has
                    # >= K entries in the typical case. Guard against the rare
                    # early-EOS cases.
                    if first_step_idx < len(iter_logits):
                        target_logit = iter_logits[first_step_idx]
                        # Mask special tokens (PAD, SOS, EOS) so they don't
                        # crowd out real part predictions in top-k.
                        masked_logits = target_logit.clone()
                        masked_logits[:, cfg.PAD_token_id] = float('-inf')
                        masked_logits[:, cfg.SOS_token_id] = float('-inf')
                        masked_logits[:, cfg.EOS_token_id] = float('-inf')
                        top2_ids = torch.topk(masked_logits, k=2, dim=-1).indices
                        in_top2 = bool((top2_ids[0].cpu() == gt_first).any().item())
                        top2_first_step_total += 1
                        top2_first_step_total_by_K[K] += 1
                        if in_top2:
                            top2_first_step_correct += 1
                            top2_first_step_correct_by_K[K] += 1

                # ---- new: set-level metrics ----
                # Compare pred and gt as sets of manipulated parts (ids 1..5).
                pred_parts = set(int(t) for t in caption[0].cpu().tolist()
                                 if 1 <= int(t) <= 5)
                gt_parts = set(int(t) for t in labels[0].cpu().tolist()
                               if 1 <= int(t) <= 5)
                if len(pred_parts) > 0 or len(gt_parts) > 0:
                    union = pred_parts | gt_parts
                    inter = pred_parts & gt_parts
                    set_iou_sum += len(inter) / len(union)
                    if pred_parts == gt_parts:
                        set_exact_match += 1
                    set_total += 1
                # K=0 case (both empty): skip — keep set metrics conditioned on K>=1.

            elif test_type == 'adaptive':
                cmp_len = max(len(torch.where(labels[0]>0)[0]), len(torch.where(caption[0]>0)[0]))
                if cmp_len == 0:
                    running_corrects += 1
                    cmp_len = 1
                else:
                    running_corrects += torch.sum(caption[:,:cmp_len].cpu() == labels[:,:cmp_len].data.cpu())
                epoch_size += image.size(0)*cmp_len

    ACC =  running_corrects.double() / epoch_size

    analysis = None
    if test_type == 'fixed':
        analysis = {}
        if first_step_total > 0:
            analysis['first_step_acc'] = first_step_correct / first_step_total

        # ---- new aggregates ----
        for k in range(6):
            if first_step_total_by_K[k] > 0:
                analysis[f'first_step_K{k}_acc'] = (
                    first_step_correct_by_K[k] / first_step_total_by_K[k])
                analysis[f'first_step_K{k}_samples'] = first_step_total_by_K[k]

        if top2_first_step_total > 0:
            analysis['top2_first_step_acc'] = (
                top2_first_step_correct / top2_first_step_total)
            for k in range(6):
                if top2_first_step_total_by_K[k] > 0:
                    analysis[f'top2_first_step_K{k}_acc'] = (
                        top2_first_step_correct_by_K[k]
                        / top2_first_step_total_by_K[k])

        if set_total > 0:
            analysis['set_exact_match_acc'] = set_exact_match / set_total
            analysis['set_iou_mean'] = set_iou_sum / set_total
            analysis['set_total'] = set_total

    return ACC, analysis


def test(args, cfg, test_dataloader, model, logger):
    test_type = args.test_type
    model  = preset_model(args, cfg, model, logger, test_type)

    ACC, analysis = evalute_transformer(cfg, test_dataloader, model, test_type)

    logger.test_acc(100*ACC)

    if analysis:
        logger.info('--- Covering Effect Analysis ---')
        if 'first_step_acc' in analysis:
            logger.info('First-step acc (chronologically earliest, most covered): {:.4f}%'.format(
                100 * analysis['first_step_acc']))

        # ---- Extended metrics for paper covering-effect arguments ----
        any_extended = any(
            key in analysis for key in (
                'first_step_K2_acc', 'top2_first_step_acc',
                'set_exact_match_acc'))
        if any_extended:
            logger.info('--- Extended Covering-Effect Metrics ---')

        # First-step acc by K (the "covering-depth conditioned first-step")
        if any(f'first_step_K{k}_acc' in analysis for k in range(6)):
            logger.info('First-step acc by K (top-1):')
            for k in range(6):
                if f'first_step_K{k}_acc' in analysis:
                    logger.info(
                        '  K={} ({} samples): first-step acc={:.4f}%'.format(
                            k, analysis[f'first_step_K{k}_samples'],
                            100 * analysis[f'first_step_K{k}_acc']))

        # Top-2 first-step (overall + by K)
        if 'top2_first_step_acc' in analysis:
            logger.info('Top-2 first-step acc (overall): {:.4f}%'.format(
                100 * analysis['top2_first_step_acc']))
            for k in range(6):
                if f'top2_first_step_K{k}_acc' in analysis:
                    logger.info(
                        '  Top-2 first-step K={}: {:.4f}%'.format(
                            k, 100 * analysis[f'top2_first_step_K{k}_acc']))

        # Set-level (order-agnostic) metrics
        if 'set_exact_match_acc' in analysis:
            logger.info(
                'Set Acc (order-agnostic exact match, K>=1, n={}): {:.4f}%'.format(
                    analysis['set_total'],
                    100 * analysis['set_exact_match_acc']))
            logger.info('Set IoU (mean Jaccard, K>=1): {:.4f}'.format(
                analysis['set_iou_mean']))


def main_worker(gpu, args, cfg):
    if gpu is not None:
        args.gpu = gpu

    init_dist(args)

    eval_log_name = 'evaluation.txt'

    model = build_model(cfg)
    log_dir = os.path.join(args.results_dir, cfg.backbone, args.dataset_name, args.log_name, eval_log_name)


    logger = setlogger(log_dir)

    logger = logging.getLogger('')
    if args.log:
        logger.info('******************************')
        logger.info(args)
        logger.info('******************************')
        logger.info(cfg.__dict__)
        logger.info('******************************')

    from datasets.dataset import SeqDeepFakeDataset

    mask_dir = getattr(cfg, 'mask_dir', None)
    use_mask = mask_dir is not None and (getattr(cfg, 'use_bayar_branch', False) or getattr(cfg, 'use_graph_branch', False))

    use_reverse = getattr(cfg, 'use_reverse_prediction', False)

    test_dataset = SeqDeepFakeDataset(
        cfg=cfg,
        mode="test",
        data_root=args.data_dir,
        dataset_name=args.dataset_name,
        mask_dir=mask_dir if use_mask else None,
        use_reverse_prediction=use_reverse,
    )

        
    if args.log:
        print('test dataset size:',len(test_dataset))
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=True, num_workers=4)
    
    test(args, cfg, test_dataloader, model, logger)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    arg = parser.add_argument

    arg('--cfg', type=str, default=None, help='path of config json file')
    arg('--results_dir', type=str, default='results')
    arg('--dataset_name', type=str, default=None)
    arg('--test_type', type=str, default=None)
    arg('--data_dir', type=str, default=None)
    arg('--log_name', '-l', type=str)
    arg('--ckpt', type=str, default=None)

    arg("--padding-part", default=3, type=int)
    arg('--label-smoothing', type=float, default=0.01)

    arg('--manual_seed', type=int, default=777)
    arg('--rank', default=-1, type=int,
                        help='node rank for distributed training')
    arg('--world_size', default=1, type=int,
                        help='world size for distributed training')
    arg('--dist-url', default='tcp://127.0.0.1:23456', type=str,
                        help='url used to set up distributed training')
    arg('--dist-backend', default='nccl', type=str,
                        help='distributed backend')
    arg('--launcher', choices=['none', 'pytorch', 'slurm', 'mpi'], default='none',
                        help='job launcher')

    args = parser.parse_args()
    set_random_seed(args.manual_seed)

    from models.configuration import Config
    cfg = Config(args.cfg)

    if args.launcher == 'none':
        args.launcher = 'pytorch'
        main_worker(0, args, cfg)
    else:
        ngpus_per_node = torch.cuda.device_count()
        args.ngpus_per_node = ngpus_per_node
        mp.spawn(main_worker, nprocs=ngpus_per_node, args=(args, cfg))