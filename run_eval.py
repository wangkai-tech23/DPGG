"""
统一本地评测脚本 — 同时支持 log11 (SeqFakeFormer) 与 TSOM 模型。

用法:
  # 测试 log11 (SeqFakeFormer)
  python run_eval.py --model ours --ckpt ./pretrained/best_model_fixed.pt

  # 测试 TSOM（默认确定性 VAE，消除随机性）
  python run_eval.py --model tsom --ckpt ./pretrained/best_model_fixed-TSOM.pt

  # 测试 TSOM（保留原始 VAE 随机采样 + DDP 包裹，尽量还原服务器行为）
  python run_eval.py --model tsom --ckpt ./pretrained/best_model_fixed-TSOM.pt \
      --no_deterministic_vae --use_ddp

TSOM 准确率差异说明:
  TSOM 的 Decoder 包含一个 VAE 模块（Shape-guided Gaussian Mapping），其中
  reparameterize() 使用 torch.randn_like() 随机采样。即使在 model.eval() 模式下，
  该随机采样仍然生效，导致每次推理结果随 RNG 状态变化。
  默认开启 --deterministic_vae 将 reparameterize 替换为确定性版本（直接返回 mu），
  这是 VAE 推理阶段的标准做法，可消除随机性并获得稳定的可复现结果。

所有扩展覆盖效应指标均在一次前向遍历中计算完成，无额外开销。
单卡 3060 (6 GB) 友好：batch_size=1，num_workers=2。
"""

import os
import sys
import argparse
import random
import logging
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

# ---------- path setup ----------
PROJ_ROOT = Path(__file__).resolve().parent          # SeqDeepFake/
WORKSPACE = PROJ_ROOT.parent                         # workspace/
TSOM_ROOT = WORKSPACE / "TSOM-main"
sys.path.insert(0, str(PROJ_ROOT))
sys.path.insert(0, str(WORKSPACE))


# ================================================================
#  Model builders
# ================================================================

def build_ours_model(cfg):
    """构建 SeqFakeFormer (log11 路径)"""
    from models import build_model
    return build_model(cfg)


def build_tsom_model(cfg):
    """构建 TSOM 模型 — 需要临时将 TSOM-main 加入 sys.path"""
    # 保存原始 path
    _orig_path = sys.path.copy()
    # 把 TSOM-main 放到最前面，让它的 models/tools/datasets 优先
    sys.path.insert(0, str(TSOM_ROOT))

    # 清理可能冲突的已加载模块
    mods_to_remove = [k for k in sys.modules if k.startswith(('models', 'tools', 'datasets'))]
    saved_mods = {}
    for k in mods_to_remove:
        saved_mods[k] = sys.modules.pop(k)

    try:
        from models import TSOM as TSOM_module
        model = TSOM_module.build_model(cfg)
    finally:
        # 恢复原始模块
        for k in list(sys.modules.keys()):
            if k.startswith(('models', 'tools', 'datasets')):
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path = _orig_path

    return model


def _patch_tsom_deterministic(model):
    """
    将 TSOM decoder 中 VAE 的 reparameterize 替换为确定性版本。

    原始实现：eps = torch.randn_like(std); return eps * std + mu
    问题：即使 model.eval()，randn_like 仍随机采样，导致每次推理结果不同。
    修复：推理时直接返回 mu（均值），这是 VAE 推理的标准做法。
    """
    # TSOM model 结构: model.transformer.decoder.layers[0] 有 reparameterize
    transformer = model.transformer if hasattr(model, 'transformer') else None
    if transformer is None:
        # 如果被 DDP 包裹
        transformer = model.module.transformer if hasattr(model, 'module') else None
    if transformer is None:
        print("[WARN] Cannot find transformer in TSOM model, skip deterministic patch.")
        return

    decoder = transformer.decoder
    for layer in decoder.layers:
        if hasattr(layer, 'reparameterize'):
            # 替换为确定性版本
            def deterministic_reparameterize(self, mu, logvar):
                return mu
            layer.reparameterize = MethodType(deterministic_reparameterize, layer)
            print(f"[INFO] Patched layer {layer.layer_index} reparameterize → deterministic (mu only)")



# ================================================================
#  Dataset loaders
# ================================================================

def build_ours_dataset(cfg, data_dir, dataset_name):
    """SeqFakeFormer dataset (支持 node_masks + reverse)"""
    from datasets.dataset import SeqDeepFakeDataset

    mask_dir = getattr(cfg, 'mask_dir', None)
    use_mask = mask_dir is not None and (
        getattr(cfg, 'use_bayar_branch', False)
        or getattr(cfg, 'use_graph_branch', False)
    )
    # 检查 mask_dir 是否存在，本地可能没有 autodl 路径
    if use_mask and not os.path.isdir(mask_dir):
        local_mask = os.path.join(data_dir, dataset_name, 'masks')
        if os.path.isdir(local_mask):
            mask_dir = local_mask
        else:
            print(f"[WARN] mask_dir '{mask_dir}' not found, also tried '{local_mask}'. Disabling masks.")
            use_mask = False
            mask_dir = None

    use_reverse = getattr(cfg, 'use_reverse_prediction', False)
    ds = SeqDeepFakeDataset(
        cfg=cfg, mode="test", data_root=data_dir,
        dataset_name=dataset_name,
        mask_dir=mask_dir if use_mask else None,
        use_reverse_prediction=use_reverse,
    )
    return ds, use_mask, use_reverse


def build_tsom_dataset(cfg, data_dir, dataset_name):
    """TSOM dataset (内置反向预测，不返回 node_masks)"""
    _orig_path = sys.path.copy()
    sys.path.insert(0, str(TSOM_ROOT))

    mods_to_remove = [k for k in sys.modules if k.startswith(('models', 'tools', 'datasets'))]
    saved_mods = {}
    for k in mods_to_remove:
        saved_mods[k] = sys.modules.pop(k)

    try:
        from datasets.dataset import SeqDeepFakeDataset as TSOMDataset
        ds = TSOMDataset(cfg=cfg, mode="test", data_root=data_dir,
                         dataset_name=dataset_name)
    finally:
        for k in list(sys.modules.keys()):
            if k.startswith(('models', 'tools', 'datasets')):
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path = _orig_path

    return ds


# ================================================================
#  Config loaders
# ================================================================

def load_ours_cfg(cfg_path):
    from models.configuration import Config
    return Config(cfg_path)


def load_tsom_cfg(cfg_path):
    _orig_path = sys.path.copy()
    sys.path.insert(0, str(TSOM_ROOT))
    mods_to_remove = [k for k in sys.modules if k.startswith(('models',))]
    saved_mods = {}
    for k in mods_to_remove:
        saved_mods[k] = sys.modules.pop(k)
    try:
        from models.configuration import Config
        cfg = Config(cfg_path)
    finally:
        for k in list(sys.modules.keys()):
            if k.startswith(('models', 'tools', 'datasets')):
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path = _orig_path
    return cfg


# ================================================================
#  Evaluation core — 完整覆盖效应指标
# ================================================================

def create_caption_and_mask(cfg):
    caption = cfg.PAD_token_id * torch.ones((1, cfg.max_position_embeddings), dtype=torch.long).cuda()
    mask = torch.ones((1, cfg.max_position_embeddings), dtype=torch.bool).cuda()
    caption[:, 0] = cfg.SOS_token_id
    mask[:, 0] = False
    return caption, mask


def evaluate(cfg, dataloader, model, model_type, test_type='fixed',
             use_mask=False, use_reverse=True):
    """
    自回归解码 + 全部覆盖效应指标。

    model_type: 'ours' 或 'tsom'，控制 forward 签名差异。
    test_type:  'fixed' 或 'adaptive'，控制准确率计算方式。
      - fixed:    对比全部 5 个位置（含 padding 位）
      - adaptive: 只对比 max(pred非零长度, gt非零长度) 个位置
    """
    model.eval()

    with torch.no_grad():
        running_corrects = 0.0
        epoch_size = 0.0

        # ---- 基础覆盖效应（仅 fixed 模式） ----
        first_step_correct = 0
        first_step_total = 0
        step_count_corrects = {k: 0.0 for k in range(6)}
        step_count_elements = {k: 0.0 for k in range(6)}
        step_count_samples = {k: 0 for k in range(6)}

        # ---- first-step by K ----
        first_step_correct_by_K = {k: 0 for k in range(6)}
        first_step_total_by_K = {k: 0 for k in range(6)}

        # ---- top-2 first-step ----
        top2_first_step_correct = 0
        top2_first_step_total = 0
        top2_first_step_correct_by_K = {k: 0 for k in range(6)}
        top2_first_step_total_by_K = {k: 0 for k in range(6)}

        # ---- set-level ----
        set_exact_match = 0
        set_iou_sum = 0.0
        set_total = 0

        # ---- reverse-prefix match ----
        prefix_match_sum = 0
        prefix_match_total = 0
        prefix_match_sum_by_K = {k: 0 for k in range(6)}
        prefix_match_total_by_K = {k: 0 for k in range(6)}

        for batch in tqdm(dataloader, desc="Evaluating"):
            # ---------- unpack batch ----------
            node_masks = None
            if model_type == 'ours' and use_mask:
                if len(batch) == 3:
                    image, labels, node_masks = batch
                    node_masks = node_masks.cuda()
                else:
                    image, labels = batch[0], batch[1]
            else:
                # TSOM dataset 返回 (image, labels)
                image, labels = batch[0], batch[1]

            caption, cap_mask = create_caption_and_mask(cfg)
            image = image.cuda()
            labels = labels.long().cuda()

            # ---------- autoregressive decode ----------
            iter_logits = []
            for i in range(cfg.max_position_embeddings - 1):
                if model_type == 'tsom':
                    predictions, _ = model(image, caption, cap_mask)
                else:
                    predictions = model(image, caption, cap_mask,
                                        node_masks=node_masks)
                predictions = predictions[:, i, :]
                iter_logits.append(predictions.detach().clone())

                predicted_id = torch.argmax(predictions, dim=-1)
                if predicted_id[0] == cfg.EOS_token_id:
                    caption = caption[:, 1:]
                    zero = torch.zeros_like(caption)
                    caption = torch.where(caption == cfg.PAD_token_id, zero, caption)
                    break

                caption[:, i + 1] = predicted_id[0]
                cap_mask[:, i + 1] = False

            if caption.shape[1] == 6:
                caption = caption[:, 1:]

            # ---------- metrics ----------
            if test_type == 'fixed':
                running_corrects += torch.sum(caption.cpu() == labels.cpu())
                epoch_size += labels.shape[1]

                K = int((labels[0] > 0).sum().item())

                if K > 0:
                    # TSOM 内置反向，log11 也用反向
                    first_step_idx = K - 1 if use_reverse else 0
                    pred_first = caption[0, first_step_idx].cpu()
                    gt_first = labels[0, first_step_idx].cpu()
                    is_correct = (pred_first == gt_first)

                    if is_correct:
                        first_step_correct += 1
                    first_step_total += 1

                    first_step_total_by_K[K] += 1
                    if is_correct:
                        first_step_correct_by_K[K] += 1

                    # top-2
                    if first_step_idx < len(iter_logits):
                        logit = iter_logits[first_step_idx].clone()
                        logit[:, cfg.PAD_token_id] = float('-inf')
                        logit[:, cfg.SOS_token_id] = float('-inf')
                        logit[:, cfg.EOS_token_id] = float('-inf')
                        top2_ids = torch.topk(logit, k=2, dim=-1).indices
                        in_top2 = bool((top2_ids[0].cpu() == gt_first).any().item())
                        top2_first_step_total += 1
                        top2_first_step_total_by_K[K] += 1
                        if in_top2:
                            top2_first_step_correct += 1
                            top2_first_step_correct_by_K[K] += 1

                # set-level
                pred_parts = set(int(t) for t in caption[0].cpu().tolist() if 1 <= int(t) <= 5)
                gt_parts = set(int(t) for t in labels[0].cpu().tolist() if 1 <= int(t) <= 5)
                if len(pred_parts) > 0 or len(gt_parts) > 0:
                    union = pred_parts | gt_parts
                    inter = pred_parts & gt_parts
                    set_iou_sum += len(inter) / len(union)
                    if pred_parts == gt_parts:
                        set_exact_match += 1
                    set_total += 1

                # prefix match
                if K > 0:
                    if use_reverse:
                        pred_seq = list(reversed(caption[0, :K].cpu().tolist()))
                        gt_seq = list(reversed(labels[0, :K].cpu().tolist()))
                    else:
                        pred_seq = caption[0, :K].cpu().tolist()
                        gt_seq = labels[0, :K].cpu().tolist()
                    match_len = 0
                    for p_tok, g_tok in zip(pred_seq, gt_seq):
                        if int(p_tok) == int(g_tok):
                            match_len += 1
                        else:
                            break
                    prefix_match_sum += match_len
                    prefix_match_total += 1
                    prefix_match_sum_by_K[K] += match_len
                    prefix_match_total_by_K[K] += 1

                step_count_corrects[K] += torch.sum(caption.cpu() == labels.cpu()).item()
                step_count_elements[K] += labels.shape[1]
                step_count_samples[K] += 1

            elif test_type == 'adaptive':
                cmp_len = max(
                    len(torch.where(labels[0] > 0)[0]),
                    len(torch.where(caption[0] > 0)[0])
                )
                if cmp_len == 0:
                    running_corrects += 1
                    cmp_len = 1
                else:
                    running_corrects += torch.sum(
                        caption[:, :cmp_len].cpu() == labels[:, :cmp_len].cpu())
                epoch_size += image.size(0) * cmp_len

    ACC = float(running_corrects) / epoch_size

    analysis = {}
    if test_type == 'fixed':
        if first_step_total > 0:
            analysis['first_step_acc'] = first_step_correct / first_step_total
        for k in range(6):
            if step_count_elements[k] > 0:
                analysis[f'K{k}_acc'] = step_count_corrects[k] / step_count_elements[k]
                analysis[f'K{k}_samples'] = step_count_samples[k]

        for k in range(6):
            if first_step_total_by_K[k] > 0:
                analysis[f'first_step_K{k}_acc'] = first_step_correct_by_K[k] / first_step_total_by_K[k]
                analysis[f'first_step_K{k}_samples'] = first_step_total_by_K[k]

        if top2_first_step_total > 0:
            analysis['top2_first_step_acc'] = top2_first_step_correct / top2_first_step_total
            for k in range(6):
                if top2_first_step_total_by_K[k] > 0:
                    analysis[f'top2_first_step_K{k}_acc'] = (
                        top2_first_step_correct_by_K[k] / top2_first_step_total_by_K[k])

        if set_total > 0:
            analysis['set_exact_match_acc'] = set_exact_match / set_total
            analysis['set_iou_mean'] = set_iou_sum / set_total
            analysis['set_total'] = set_total

        if prefix_match_total > 0:
            analysis['prefix_match_mean'] = prefix_match_sum / prefix_match_total
            for k in range(6):
                if prefix_match_total_by_K[k] > 0:
                    analysis[f'prefix_match_K{k}_mean'] = (
                        prefix_match_sum_by_K[k] / prefix_match_total_by_K[k])

    return ACC, analysis


# ================================================================
#  Pretty print
# ================================================================

def print_results(ACC, analysis, model_name, test_type='fixed'):
    acc_label = "Fixed-Acc" if test_type == 'fixed' else "Adaptive-Acc"
    print("\n" + "=" * 70)
    print(f"  {model_name} — Test {acc_label}: {100 * ACC:.4f}%")
    print("=" * 70)

    if test_type == 'fixed' and analysis:
        print("\n--- Covering Effect Analysis (Basic) ---")
        if 'first_step_acc' in analysis:
            print(f"  First-step acc (most covered): {100 * analysis['first_step_acc']:.4f}%")
        for k in range(6):
            if f'K{k}_acc' in analysis:
                print(f"  K={k} ({analysis[f'K{k}_samples']} samples): acc={100 * analysis[f'K{k}_acc']:.4f}%")

        print("\n--- Extended Covering-Effect Metrics ---")

        # first-step by K
        if any(f'first_step_K{k}_acc' in analysis for k in range(6)):
            print("  First-step acc by K (top-1):")
            for k in range(6):
                if f'first_step_K{k}_acc' in analysis:
                    print(f"    K={k} ({analysis[f'first_step_K{k}_samples']} samples): "
                          f"{100 * analysis[f'first_step_K{k}_acc']:.4f}%")

        # top-2
        if 'top2_first_step_acc' in analysis:
            print(f"  Top-2 first-step acc (overall): {100 * analysis['top2_first_step_acc']:.4f}%")
            for k in range(6):
                if f'top2_first_step_K{k}_acc' in analysis:
                    print(f"    Top-2 first-step K={k}: {100 * analysis[f'top2_first_step_K{k}_acc']:.4f}%")

        # set-level
        if 'set_exact_match_acc' in analysis:
            print(f"  Set Acc (exact match, n={analysis['set_total']}): "
                  f"{100 * analysis['set_exact_match_acc']:.4f}%")
            print(f"  Set IoU (mean Jaccard): {analysis['set_iou_mean']:.4f}")

        # prefix match
        if 'prefix_match_mean' in analysis:
            print(f"  Reverse-prefix match (overall mean): {analysis['prefix_match_mean']:.4f}")
            for k in range(6):
                if f'prefix_match_K{k}_mean' in analysis:
                    print(f"    prefix-match K={k}: {analysis[f'prefix_match_K{k}_mean']:.4f}")

    print("=" * 70 + "\n")


# ================================================================
#  Main
# ================================================================

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def main():
    parser = argparse.ArgumentParser(description="Unified evaluation with covering-effect metrics")
    parser.add_argument('--model', choices=['ours', 'tsom'], required=True,
                        help='ours = SeqFakeFormer (log11), tsom = TSOM baseline')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Path to checkpoint (.pt file)')
    parser.add_argument('--test_type', type=str, choices=['fixed', 'adaptive'], default='fixed',
                        help='fixed = compare all 5 positions; adaptive = compare only non-zero length')
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='Data root directory')
    parser.add_argument('--dataset_name', type=str, default='facial_components')
    parser.add_argument('--seed', type=int, default=777)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--deterministic_vae', action='store_true', default=True,
                        help='Patch TSOM VAE reparameterize to be deterministic (default: True)')
    parser.add_argument('--no_deterministic_vae', dest='deterministic_vae', action='store_false',
                        help='Keep TSOM VAE stochastic (original behavior)')
    parser.add_argument('--use_ddp', action='store_true', default=False,
                        help='Wrap model in DDP before eval (matches TSOM original test.py)')
    parser.add_argument('--cfg', type=str, default=None,
                        help='Override config path (default: swin_base_graph.json for ours)')
    args = parser.parse_args()

    set_random_seed(args.seed)

    # ---- init minimal DDP (single GPU) ----
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29599'
    if not dist.is_initialized():
        dist.init_process_group(backend='gloo', init_method='env://',
                                world_size=1, rank=0)
    torch.cuda.set_device(0)

    # ---- build model + load checkpoint ----
    if args.model == 'ours':
        cfg_path = args.cfg if args.cfg else str(PROJ_ROOT / 'configs' / 'swin_base_graph.json')
        cfg = load_ours_cfg(cfg_path)
        model = build_ours_model(cfg)
        use_reverse = getattr(cfg, 'use_reverse_prediction', False)
    else:
        cfg_path = str(TSOM_ROOT / 'configs' / 'r50.json')
        cfg = load_tsom_cfg(cfg_path)
        model = build_tsom_model(cfg)
        use_reverse = True  # TSOM 内置反向

    # 加载权重 — 根据 test_type 选择对应的 state_dict key
    print(f"Loading checkpoint: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location='cpu')

    if args.test_type == 'adaptive':
        state_key = 'best_state_dict_adaptive'
        acc_key = 'best_val_acc_adaptive'
    else:
        state_key = 'best_state_dict_fixed'
        acc_key = 'best_val_acc_fixed'

    if state_key in ckpt:
        model.load_state_dict(ckpt[state_key])
        print(f"  {acc_key}: {ckpt.get(acc_key, 'N/A')}")
    elif 'best_state_dict_fixed' in ckpt:
        # fallback: adaptive checkpoint 不存在时用 fixed
        print(f"[WARN] '{state_key}' not found in checkpoint, falling back to 'best_state_dict_fixed'")
        model.load_state_dict(ckpt['best_state_dict_fixed'])
        print(f"  best_val_acc_fixed: {ckpt.get('best_val_acc_fixed', 'N/A')}")
    elif 'state_dict' in ckpt:
        model.load_state_dict(ckpt['state_dict'])
        print("  Loaded from 'state_dict' key")
    else:
        raise KeyError(f"Cannot find state_dict in checkpoint. Available keys: {list(ckpt.keys())}")

    model.cuda()
    model.eval()

    # ---- TSOM VAE deterministic patch ----
    if args.model == 'tsom' and args.deterministic_vae:
        print("[INFO] Patching TSOM VAE for deterministic inference...")
        _patch_tsom_deterministic(model)

    # ---- optional DDP wrapping (matches TSOM original test.py) ----
    if args.use_ddp:
        print("[INFO] Wrapping model with DDP (find_unused_parameters=True)...")
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[0], find_unused_parameters=True)

    # ---- build dataset ----
    if args.model == 'ours':
        dataset, use_mask, _ = build_ours_dataset(cfg, args.data_dir, args.dataset_name)
    else:
        dataset = build_tsom_dataset(cfg, args.data_dir, args.dataset_name)
        use_mask = False

    print(f"Test dataset size: {len(dataset)}")
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)

    # ---- evaluate ----
    model_name = "SeqFakeFormer (log11)" if args.model == 'ours' else "TSOM (WACV 2025)"
    ACC, analysis = evaluate(cfg, dataloader, model, args.model,
                             test_type=args.test_type,
                             use_mask=use_mask, use_reverse=use_reverse)

    print_results(ACC, analysis, model_name, test_type=args.test_type)

    # ---- save to file ----
    acc_label = "Fixed-Acc" if args.test_type == 'fixed' else "Adaptive-Acc"
    out_file = f"eval_results_{args.model}_{args.test_type}.txt"
    with open(out_file, 'w') as f:
        f.write(f"{model_name} — Test {acc_label}: {100 * ACC:.4f}%\n")
        f.write(f"Checkpoint: {args.ckpt}\n\n")
        for key, val in analysis.items():
            if isinstance(val, float):
                f.write(f"{key}: {val:.6f}\n")
            else:
                f.write(f"{key}: {val}\n")
    print(f"Results saved to {out_file}")


if __name__ == '__main__':
    main()
