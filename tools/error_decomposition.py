#!/usr/bin/env python3
"""
Error Decomposition Analysis for Sequential DeepFake Detection.

Compares DPGG and TSOM++ on the same test split and breaks down
prediction errors into 5 mutually exclusive categories
(priority-ordered, first match wins):

  1. correct_sequence                – exact match
  2. wrong_length                    – predicted and true lengths differ
  3. correct_set_wrong_order         – same set of parts, wrong order
  4. correct_length_partially_correct_set – same length, partial set overlap
  5. completely_wrong                – same length, zero set overlap

Usage:
  # DPGG on facial_components
  python tools/error_decomposition.py \
      --method dpgg \
      --config ./configs/swin_base_graph.json \
      --checkpoint ./pretrained/best_model_fixed-75.53.pt \
      --dataset facial_components \
      --output_dir outputs/error_decomposition/dpgg_components

  # TSOM on facial_components
  python tools/error_decomposition.py \
      --method tsom \
      --config ../TSOM-main/configs/r50.json \
      --checkpoint ./pretrained/best_model_fixed-TSOM.pt \
      --dataset facial_components \
      --output_dir outputs/error_decomposition/tsom_components

  # DPGG on facial_attributes
  python tools/error_decomposition.py \
      --method dpgg \
      --config ./configs/swin_base_graph_attr.json \
      --checkpoint ./pretrained/best_model_fixed_attr.pt \
      --dataset facial_attributes \
      --output_dir outputs/error_decomposition/dpgg_attributes

  # TSOM on facial_attributes
  python tools/error_decomposition.py \
      --method tsom \
      --config ../TSOM-main/configs/r50.json \
      --checkpoint ./pretrained/best_model_fixed-TSOM-attr.pt \
      --dataset facial_attributes \
      --output_dir outputs/error_decomposition/tsom_attributes
"""

import os
import sys
import argparse
import json
import random
import csv
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

# ---------- path setup ----------
PROJ_ROOT = Path(__file__).resolve().parent.parent  # SeqDeepFake/
WORKSPACE = PROJ_ROOT.parent                         # workspace/
TSOM_ROOT = WORKSPACE / "TSOM-main"
sys.path.insert(0, str(PROJ_ROOT))
sys.path.insert(0, str(WORKSPACE))


# ================================================================
#  Config loaders
# ================================================================

def load_dpgg_config(cfg_path):
    """Load DPGG (ours) config JSON."""
    from models.configuration import Config
    return Config(cfg_path)


def load_tsom_config(cfg_path):
    """Load TSOM config JSON (needs TSOM-main on sys.path)."""
    _orig_path = sys.path.copy()
    sys.path.insert(0, str(TSOM_ROOT))
    saved = {}
    for k in list(sys.modules.keys()):
        if k.startswith(('models', 'tools', 'datasets')):
            saved[k] = sys.modules.pop(k)
    try:
        from models.configuration import Config
        cfg = Config(cfg_path)
    finally:
        for k in list(sys.modules.keys()):
            if k.startswith(('models', 'tools', 'datasets')):
                sys.modules.pop(k, None)
        sys.modules.update(saved)
        sys.path = _orig_path
    return cfg


# ================================================================
#  Model builders
# ================================================================

def build_dpgg_model(cfg):
    """Build DPGG (SeqFakeFormer-based) model."""
    from models import build_model
    return build_model(cfg)


def build_tsom_model(cfg):
    """Build TSOM model (requires TSOM-main on sys.path, isolates imports)."""
    _orig_path = sys.path.copy()
    sys.path.insert(0, str(TSOM_ROOT))
    saved = {}
    for k in list(sys.modules.keys()):
        if k.startswith(('models', 'tools', 'datasets')):
            saved[k] = sys.modules.pop(k)
    try:
        from models import TSOM as TSOM_module
        model = TSOM_module.build_model(cfg)
    finally:
        for k in list(sys.modules.keys()):
            if k.startswith(('models', 'tools', 'datasets')):
                sys.modules.pop(k, None)
        sys.modules.update(saved)
        sys.path = _orig_path
    return model


def patch_tsom_deterministic(model):
    """
    Replace TSOM decoder VAE reparameterize with deterministic version.

    TSOM uses torch.randn_like() inside reparameterize(), which injects
    randomness even in eval() mode.  Following the standard VAE inference
    convention we return mu directly, making results reproducible.
    """
    transformer = model.transformer if hasattr(model, 'transformer') else None
    if transformer is None:
        transformer = model.module.transformer if hasattr(model, 'module') else None
    if transformer is None:
        print("[WARN] Cannot find TSOM transformer – skip deterministic patch.")
        return
    decoder = transformer.decoder
    for layer in decoder.layers:
        if hasattr(layer, 'reparameterize'):
            def _det_reparam(self, mu, logvar):
                return mu
            layer.reparameterize = MethodType(_det_reparam, layer)
            print(f"[INFO] TSOM layer {layer.layer_index}: reparameterize → mu-only")


# ================================================================
#  Dataset builder
# ================================================================

def build_dataset(cfg, data_dir, dataset_name, method):
    """
    Build test dataset and return (dataset, use_mask, use_reverse).

    DPGG:  uses SeqDeepFake/ datasets, may load SegFace node masks.
    TSOM:  uses TSOM-main's own SeqDeepFakeDataset variant.
           Both models use reverse prediction internally.
    """
    if method == 'dpgg':
        from datasets.dataset import SeqDeepFakeDataset as OurDataset
        mask_dir = getattr(cfg, 'mask_dir', None)
        use_mask = mask_dir is not None and (
            getattr(cfg, 'use_bayar_branch', False)
            or getattr(cfg, 'use_graph_branch', False)
        )
        if use_mask and not os.path.isdir(mask_dir):
            local_mask = os.path.join(data_dir, dataset_name, 'masks')
            if os.path.isdir(local_mask):
                mask_dir = local_mask
            else:
                print(f"[WARN] mask_dir '{mask_dir}' not found. Disabling masks.")
                use_mask = False
                mask_dir = None
        use_reverse = getattr(cfg, 'use_reverse_prediction', False)
        ds = OurDataset(
            cfg=cfg, mode="test", data_root=data_dir,
            dataset_name=dataset_name,
            mask_dir=mask_dir if use_mask else None,
            use_reverse_prediction=use_reverse,
        )
        return ds, use_mask, use_reverse

    else:  # tsom
        _orig_path = sys.path.copy()
        sys.path.insert(0, str(TSOM_ROOT))
        saved = {}
        for k in list(sys.modules.keys()):
            if k.startswith(('models', 'tools', 'datasets')):
                saved[k] = sys.modules.pop(k)
        try:
            from datasets.dataset import SeqDeepFakeDataset as TSOMDataset
            ds = TSOMDataset(cfg=cfg, mode="test", data_root=data_dir,
                             dataset_name=dataset_name)
        finally:
            for k in list(sys.modules.keys()):
                if k.startswith(('models', 'tools', 'datasets')):
                    sys.modules.pop(k, None)
            sys.modules.update(saved)
            sys.path = _orig_path
        # TSOM always uses reverse prediction internally.
        return ds, False, True


# ================================================================
#  Autoregressive decoding
# ================================================================

def _init_caption(cfg):
    """Create initial caption tensor: SOS + PAD × (max_len - 1)."""
    caption = cfg.PAD_token_id * torch.ones(
        (1, cfg.max_position_embeddings), dtype=torch.long).cuda()
    mask = torch.ones((1, cfg.max_position_embeddings), dtype=torch.bool).cuda()
    caption[:, 0] = cfg.SOS_token_id
    mask[:, 0] = False
    return caption, mask


def _caption_to_tokens(caption_row, cfg):
    """
    Extract manipulation tokens (1..5) from a decoded caption row.

    Strips SOS (0), EOS (6), PAD (7), and padding zeros.
    Tokens are returned in model-output order
    (reverse chronological when use_reverse_prediction=True).
    """
    tokens = []
    for t in caption_row.tolist():
        t = int(t)
        if t in (cfg.SOS_token_id, cfg.EOS_token_id, cfg.PAD_token_id, 0):
            continue
        tokens.append(t)
    return tokens


def decode_dpgg(model, image, node_masks, cfg):
    """
    Autoregressive decode for DPGG.

    DPGG forward: model(image, caption, cap_mask, node_masks=node_masks)
    Returns logits (1, 6, 8).  Caption is filled token-by-token.

    When use_reverse_prediction=True, the output order is
    REVERSE chronological (last manipulation → first manipulation).
    """
    model.eval()
    caption, cap_mask = _init_caption(cfg)
    if not image.is_cuda:
        image = image.cuda()

    with torch.no_grad():
        for i in range(cfg.max_position_embeddings - 1):
            out = model(image, caption, cap_mask, node_masks=node_masks)
            logits_i = out[:, i, :]                     # (1, 8)
            pred_id = torch.argmax(logits_i, dim=-1)

            if pred_id[0] == cfg.EOS_token_id:
                # EOS encountered → truncate SOS column and stop
                caption = caption[:, 1:]
                caption = torch.where(
                    caption == cfg.PAD_token_id,
                    torch.zeros_like(caption), caption)
                break

            caption[:, i + 1] = pred_id[0]
            cap_mask[:, i + 1] = False

    if caption.shape[1] == 6:
        caption = caption[:, 1:]

    return _caption_to_tokens(caption[0], cfg)


def decode_tsom(model, image, cfg):
    """
    Autoregressive decode for TSOM.

    TSOM forward: model(image, caption, cap_mask) → (predictions, _)
    Returns logits (1, 6, 8).  Output order is REVERSE chronological
    because TSOM is trained with reverse prediction.
    """
    model.eval()
    caption, cap_mask = _init_caption(cfg)
    if not image.is_cuda:
        image = image.cuda()

    with torch.no_grad():
        for i in range(cfg.max_position_embeddings - 1):
            out, _ = model(image, caption, cap_mask)
            logits_i = out[:, i, :]                     # (1, 8)
            pred_id = torch.argmax(logits_i, dim=-1)

            if pred_id[0] == cfg.EOS_token_id:
                caption = caption[:, 1:]
                caption = torch.where(
                    caption == cfg.PAD_token_id,
                    torch.zeros_like(caption), caption)
                break

            caption[:, i + 1] = pred_id[0]
            cap_mask[:, i + 1] = False

    if caption.shape[1] == 6:
        caption = caption[:, 1:]

    return _caption_to_tokens(caption[0], cfg)


# ================================================================
#  Label extraction from dataset
# ================================================================

def extract_gt_tokens(label_tensor):
    """
    Extract ground-truth manipulation tokens from a label tensor.

    Dataset provides labels as FloatTensor of length 5, e.g.
    [3, 2, 1, 0, 0] for K=3.
    When use_reverse_prediction=True the non-zero prefix is in
    REVERSE chronological order (same order the model outputs).
    Trailing zeros (padding) are stripped.
    """
    tokens = []
    for t in label_tensor.tolist():
        t = int(t)
        if t == 0:
            break
        tokens.append(t)
    return tokens


# ================================================================
#  Order conversion
# ================================================================

def to_chronological(seq, use_reverse):
    """If the sequence is in reverse order, flip it to chronological."""
    return list(reversed(seq)) if use_reverse else seq


# ================================================================
#  Error classification — mutually exclusive, priority-ordered
# ================================================================

def classify_error(pred_chrono, gt_chrono):
    """
    Classify one prediction into exactly one error type.

    Priority (first match wins):
      1. correct_sequence                — identical sequences
      2. wrong_length                    — lengths differ
      3. correct_set_wrong_order         — same set, different order
      4. correct_length_partially_correct_set — partial set overlap
      5. completely_wrong                — zero set overlap
    """
    if pred_chrono == gt_chrono:
        return "correct_sequence"
    if len(pred_chrono) != len(gt_chrono):
        return "wrong_length"

    pred_set = set(pred_chrono)
    gt_set = set(gt_chrono)

    if pred_set == gt_set:
        return "correct_set_wrong_order"
    if len(pred_set & gt_set) > 0:
        return "correct_length_partially_correct_set"
    return "completely_wrong"


# ================================================================
#  Main inference loop
# ================================================================

ERROR_LABELS = [
    "correct_sequence",
    "correct_set_wrong_order",
    "correct_length_partially_correct_set",
    "wrong_length",
    "completely_wrong",
]

ERROR_DISPLAY = {
    "correct_sequence":                    "Correct sequence",
    "correct_set_wrong_order":             "Correct set but wrong order",
    "correct_length_partially_correct_set":"Correct length and partially correct set",
    "wrong_length":                        "Wrong length",
    "completely_wrong":                    "Completely wrong",
}


def run_inference(cfg, dataloader, model, method, use_mask, use_reverse):
    """Run autoregressive inference and return per-sample result dicts."""
    results = []

    for idx, batch in enumerate(tqdm(dataloader, desc=f"Inference ({method})")):
        # Unpack batch (DPGG may include node_masks as 3rd element)
        node_masks = None
        if method == 'dpgg' and use_mask and len(batch) == 3:
            image, labels, node_masks = batch
            node_masks = node_masks.cuda()
        else:
            image, labels = batch[0], batch[1]

        image = image.cuda()
        labels = labels.long().cuda()

        # ---- decode prediction (model-output order = reverse chronological) ----
        if method == 'dpgg':
            pred_model_order = decode_dpgg(model, image, node_masks, cfg)
        else:
            pred_model_order = decode_tsom(model, image, cfg)

        # ---- extract GT tokens (dataset label order = reverse chronological) ----
        gt_dataset_order = extract_gt_tokens(labels[0])

        # ---- convert both to chronological order ----
        pred_chrono = to_chronological(pred_model_order, use_reverse)
        gt_chrono   = to_chronological(gt_dataset_order, use_reverse)

        K = len(gt_chrono)
        seq_correct = (pred_chrono == gt_chrono)
        first_correct = (
            True if K == 0 else
            (len(pred_chrono) > 0 and pred_chrono[0] == gt_chrono[0])
        )
        error_type = classify_error(pred_chrono, gt_chrono)

        # ---- image path ----
        img_path = dataloader.dataset.data[idx][0]

        results.append({
            "sample_id": idx,
            "image_path": img_path,
            "dataset": getattr(dataloader.dataset, 'dataset_name',
                               cfg.dataset if hasattr(cfg, 'dataset') else 'unknown'),
            "gt_seq": gt_chrono,
            "pred_seq": pred_chrono,
            "K": K,
            "sequence_correct": seq_correct,
            "first_step_correct": first_correct,
            "error_type": error_type,
        })

    return results


# ================================================================
#  Output helpers
# ================================================================

def save_results(results, method, dataset_name, output_dir):
    """Write predictions.jsonl, error_summary.csv, error_summary_by_k.csv."""
    os.makedirs(output_dir, exist_ok=True)

    # ---- predictions.jsonl ----
    jl_path = os.path.join(output_dir, "predictions.jsonl")
    with open(jl_path, 'w') as f:
        for r in results:
            f.write(json.dumps({
                "sample_id": r["sample_id"],
                "image_path": r["image_path"],
                "dataset": dataset_name,
                "gt_seq": r["gt_seq"],
                "pred_seq": r["pred_seq"],
                "K": r["K"],
                "sequence_correct": r["sequence_correct"],
                "first_step_correct": r["first_step_correct"],
                "error_type": r["error_type"],
            }) + '\n')
    print(f"Saved {len(results)} predictions → {jl_path}")

    # ---- error_summary.csv ----
    total = len(results)
    counts = {et: 0 for et in ERROR_LABELS}
    for r in results:
        counts[r["error_type"]] += 1

    csv_path = os.path.join(output_dir, "error_summary.csv")
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["method", "dataset", "error_type", "count", "percentage"])
        for et in ERROR_LABELS:
            cnt = counts[et]
            pct = (cnt / total * 100) if total > 0 else 0.0
            w.writerow([method, dataset_name, et, cnt, f"{pct:.2f}"])
    print(f"Saved error summary → {csv_path}")

    # ---- error_summary_by_k.csv ----
    byk_path = os.path.join(output_dir, "error_summary_by_k.csv")
    with open(byk_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["method", "dataset", "K", "error_type", "count", "percentage"])
        for k in range(1, 6):
            k_res = [r for r in results if r["K"] == k]
            k_total = len(k_res)
            if k_total == 0:
                continue
            for et in ERROR_LABELS:
                cnt = sum(1 for r in k_res if r["error_type"] == et)
                pct = (cnt / k_total * 100) if k_total > 0 else 0.0
                w.writerow([method, dataset_name, k, et, cnt, f"{pct:.2f}"])
    print(f"Saved per-K error summary → {byk_path}")


def print_summary(results, method, dataset_name):
    """Print clean terminal summary."""
    total = len(results)
    counts = {et: 0 for et in ERROR_LABELS}
    for r in results:
        counts[r["error_type"]] += 1

    print("\n" + "=" * 60)
    print(f"  Dataset: {dataset_name}")
    print(f"  Method:  {method.upper()}")
    print("-" * 60)
    for et in ERROR_LABELS:
        cnt = counts[et]
        pct = (cnt / total * 100) if total > 0 else 0.0
        label = ERROR_DISPLAY.get(et, et)
        print(f"  {label:42s}: {pct:6.2f}%  ({cnt}/{total})")
    print("=" * 60 + "\n")


# ================================================================
#  Checkpoint loading
# ================================================================

def load_checkpoint(model, ckpt_path, test_type='fixed'):
    """Load model weights, auto-detecting state_dict key."""
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu')

    state_key = 'best_state_dict_adaptive' if test_type == 'adaptive' else 'best_state_dict_fixed'
    acc_key   = 'best_val_acc_adaptive'     if test_type == 'adaptive' else 'best_val_acc_fixed'

    if state_key in ckpt:
        model.load_state_dict(ckpt[state_key])
        print(f"  {acc_key}: {ckpt.get(acc_key, 'N/A')}")
    elif 'best_state_dict_fixed' in ckpt:   # fallback
        print(f"[WARN] '{state_key}' not found, falling back to 'best_state_dict_fixed'")
        model.load_state_dict(ckpt['best_state_dict_fixed'])
    elif 'state_dict' in ckpt:
        model.load_state_dict(ckpt['state_dict'])
        print("  Loaded from 'state_dict'")
    else:
        raise KeyError(f"Cannot find state_dict. Keys: {list(ckpt.keys())}")


# ================================================================
#  Main
# ================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def main():
    parser = argparse.ArgumentParser(
        description="Error Decomposition Analysis for Sequential DeepFake Detection")
    parser.add_argument('--method', choices=['dpgg', 'tsom'], required=True)
    parser.add_argument('--config', type=str, required=True,
                        help='Path to model config JSON')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (.pt)')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['facial_components', 'facial_attributes'])
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--seed', type=int, default=777)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--test_type', type=str, default='fixed',
                        choices=['fixed', 'adaptive'])
    args = parser.parse_args()

    set_seed(args.seed)

    # ---- minimal DDP (single GPU, world_size=1, required by codebase) ----
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29599'
    if not dist.is_initialized():
        dist.init_process_group(backend='gloo', init_method='env://',
                                world_size=1, rank=0)
    torch.cuda.set_device(0)

    # ---- config ----
    if args.method == 'dpgg':
        cfg = load_dpgg_config(args.config)
    else:
        cfg = load_tsom_config(args.config)

    # ---- model ----
    if args.method == 'dpgg':
        model = build_dpgg_model(cfg)
    else:
        model = build_tsom_model(cfg)

    load_checkpoint(model, args.checkpoint, args.test_type)
    model.cuda()
    model.eval()

    if args.method == 'tsom':
        print("[INFO] Patching TSOM VAE for deterministic inference ...")
        patch_tsom_deterministic(model)

    # ---- dataset ----
    dataset, use_mask, use_reverse = build_dataset(
        cfg, args.data_dir, args.dataset, args.method)
    print(f"Test dataset size: {len(dataset)}")
    print(f"use_reverse = {use_reverse}, use_mask = {use_mask}")
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)

    # ---- run ----
    results = run_inference(cfg, loader, model, args.method,
                            use_mask, use_reverse)

    # ---- save & print ----
    save_results(results, args.method, args.dataset, args.output_dir)
    print_summary(results, args.method, args.dataset)


if __name__ == '__main__':
    main()
