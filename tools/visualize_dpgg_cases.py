#!/usr/bin/env python3
"""
Qualitative Visualization for DPGG (Dual-branch Part-aware Graph-Guided).

Reads DPGG and TSOM error-decomposition JSONL files, selects
interesting comparison cases, and saves individual images for
manual figure assembly later.

Usage:
  python tools/visualize_dpgg_cases.py \
      --dpgg_config ./configs/swin_base_graph.json \
      --dpgg_checkpoint ./pretrained/best_model_fixed-75.53.pt \
      --dpgg_jsonl outputs/error_decomposition/dpgg_components/predictions.jsonl \
      --tsom_jsonl outputs/error_decomposition/tsom_components/predictions.jsonl \
      --dataset facial_components \
      --output_dir outputs/qualitative_components
"""

import os, sys, json, argparse, math
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import transforms as T
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

# ---------- path ----------
PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_ROOT))

from models.configuration import Config
from models import build_model

# ================================================================
#  Constants
# ================================================================

PART_NAMES_COMP = ['hair', 'nose', 'eye', 'eyebrow', 'lip']
PART_NAMES_ATTR = ['bangs', 'eyeglasses', 'beard', 'smiling', 'young']
PART_ORDER = ['hair', 'nose', 'eye', 'eyebrow', 'lip']   # token order 1-5
PART_COLORS_5 = ['#C4956A', '#E8B4B8', '#9B7EC4', '#8B6914', '#D94A4A']  # hair,nose,eye,eyebrow,lip

CASE_TYPES = [
    'sequence_recovery_success',
    'first_step_recovery_success',
    'deep_sequence_case',
    'failure_case',
]
MAX_PER_TYPE = 3


# ================================================================
#  Graph-Attention Capture Wrapper
# ================================================================

class GraphAttentionCapture(nn.Module):
    """
    Wraps nn.MultiheadAttention to intercept graph cross-attention weights.

    The original MHA returns (attn_output, None) when need_weights=False.
    This wrapper forces need_weights=True, stores the averaged weights,
    and preserves the tuple return convention so that [0] indexing in
    the MSCA decoder code still extracts attn_output correctly.

    Captured weights are averaged across heads and stored as:
        (B, tgt_len, src_len)  where tgt_len=6, src_len=9 (5 parts + 4 context)
    """
    def __init__(self, mha_module):
        super().__init__()
        self.mha = mha_module
        self.last_weights = None  # (B, 6, 9) after averaging

    def forward(self, query, key, value, **kwargs):
        out, weights = self.mha(
            query, key, value,
            need_weights=True,
            average_attn_weights=True,
            **kwargs,
        )
        self.last_weights = weights.detach().cpu() if weights is not None else None
        return out, None   # tuple: [0] → attn_output, preserves original convention


def _wrap_graph_attentions(model):
    """Replace each decoder layer's cross_attn_graph with capture wrapper."""
    wrappers = []
    for i, layer in enumerate(model.decoder.layers):
        wrapper = GraphAttentionCapture(layer.cross_attn_graph)
        wrapper.to(next(layer.parameters()).device)
        layer.cross_attn_graph = wrapper
        wrappers.append(wrapper)
    return wrappers


# ================================================================
#  Analysis utilities  (no model code modification)
# ================================================================

def compute_fusion_features(model, x):
    """Re-compute F_fuse from input x without modifying model code.

    Returns F_fuse (1, 256, 64, 64) or None on failure.
    """
    try:
        with torch.no_grad():
            shallow, s2, s3, s4 = model.backbone.forward_multiscale(x)
            noise = model.noise_extractor(x)
            shallow_2d = shallow.view(1, 64, 64, 96).permute(0, 3, 1, 2)
            if noise.shape[-2:] != (64, 64):
                noise = F.interpolate(noise, size=(64, 64), mode='bilinear', align_corners=False)
            F_fuse = model.feature_fusion(noise, shallow_2d)
            return F_fuse
    except Exception as e:
        print(f"  [WARN] compute_fusion_features: {e}")
        return None


def compute_anomaly_map(graph_builder, F_fuse):
    """Sigmoid of score_conv(F_fuse) → (1, 1, 64, 64)."""
    with torch.no_grad():
        return torch.sigmoid(graph_builder.score_conv(F_fuse))


def compute_centers(graph_builder, anomaly_map, part_mask, n=3):
    """Return (n,) int-tensor of flattened indices in [0, H*W-1]."""
    with torch.no_grad():
        return graph_builder._select_topn(anomaly_map, part_mask, n)


def compute_part_anomaly_scores(anomaly_map, node_masks):
    """Per-part mean anomaly score as a fallback evidence metric."""
    scores = []
    for p in range(5):
        m = node_masks[0, p]          # (64, 64)
        area = m.sum().clamp(min=1)
        s = (anomaly_map[0, 0] * m).sum() / area
        scores.append(float(s.item()))
    return scores


def compute_evidence_scores(wrappers, anomaly_map, node_masks):
    """
    Primary:  average graph cross-attention weights across query positions
              and decoder layers → 5 part-token scores.
    Fallback: per-part mean anomaly score.
    Returns (evidence_scores: list[float], evidence_type: str).
    """
    # Try graph attention first
    all_weights = []
    for w in wrappers:
        if w.last_weights is not None:
            all_weights.append(w.last_weights)  # each (1, 6, 9)
    if all_weights:
        stacked = torch.stack(all_weights, dim=0)          # (n_layers, 1, 6, 9)
        avg = stacked.mean(dim=0).mean(dim=1)               # (1, 9)
        part_attn = avg[0, :5].tolist()                    # first 5 = part tokens
        return [float(v) for v in part_attn], "graph_attention"

    # Fallback
    scores = compute_part_anomaly_scores(anomaly_map, node_masks)
    return scores, "part_anomaly_score"


# ================================================================
#  Image helpers
# ================================================================

DENORM_MEAN = (0.5, 0.5, 0.5)
DENORM_STD  = (0.5, 0.5, 0.5)

def load_raw_image(path, size=256):
    """Load image from disk and resize (no normalization). Returns RGB PIL."""
    img = Image.open(path).convert('RGB')
    img = img.resize((size, size), Image.BICUBIC)
    return img

def denorm_tensor(t):
    """t: (3,H,W) in [-1,1] → (H,W,3) uint8 [0,255]."""
    img = t.clone()
    for c in range(3):
        img[c] = img[c] * DENORM_STD[c] + DENORM_MEAN[c]
    img = img.clamp(0, 1).permute(1, 2, 0).mul(255).byte().cpu().numpy()
    return img


# ================================================================
#  Visualization functions  (each saves one PNG)
# ================================================================

def save_input_image(raw_img, out_path):
    """Save unprocessed input image."""
    raw_img.save(out_path)


def _pixel_overlay(raw_img, amap_norm, alpha, out_path):
    """Core: colormap + quadratic-alpha blend onto raw_img."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image as PILImage
    bg = np.array(raw_img).astype(np.float32) / 255.0
    hmap_rgb = (plt.cm.Reds(amap_norm, bytes=False)[:, :, :3] * 255).astype(np.uint8)
    hmap_arr = np.array(PILImage.fromarray(hmap_rgb).resize(
        raw_img.size, PILImage.BICUBIC)).astype(np.float32) / 255.0
    per_pixel_alpha = (amap_norm ** 2) * alpha
    alpha_arr = np.array(PILImage.fromarray(
        (per_pixel_alpha * 255).astype(np.uint8), mode='L'
    ).resize(raw_img.size, PILImage.BICUBIC)).astype(np.float32) / 255.0
    blended = bg * (1 - alpha_arr[:, :, np.newaxis]) \
              + hmap_arr * alpha_arr[:, :, np.newaxis]
    PILImage.fromarray((blended.clip(0, 1) * 255).astype(np.uint8)).save(out_path)


def save_anomaly_overlay(raw_img, anomaly_map, out_path, alpha=0.65):
    """Raw pixel-level anomaly heatmap (global percentile normalization).

    NPR residuals are naturally stronger in high-texture regions (hair),
    so the raw overlay is often hair-dominated.  Kept for reference only.
    """
    amap = anomaly_map[0, 0].cpu().numpy().astype(np.float32)
    vmin = np.percentile(amap, 70)
    vmax = np.percentile(amap, 99.5)
    if vmax - vmin < 1e-8:
        vmin, vmax = np.percentile(amap, 50), np.percentile(amap, 99.9)
    amap_norm = np.clip((amap - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)
    _pixel_overlay(raw_img, amap_norm, alpha, out_path)


def save_partwise_anomaly_overlay(raw_img, anomaly_map, node_masks, out_path, alpha=0.65):
    """Part-wise normalized anomaly overlay.

    The anomaly map is normalized independently inside each of the 5
    facial-part masks (percentile 10→99 within each mask).  This removes
    the global hair-texture bias and makes within-part contrast visible.
    """
    amap = anomaly_map[0, 0].cpu().numpy().astype(np.float32)
    masks = node_masks[0].cpu().numpy().astype(np.float32)
    amap_norm = np.zeros_like(amap)
    for p in range(5):
        m = masks[p]
        region = amap[m > 0.5]
        if len(region) < 10:
            continue
        pmin = np.percentile(region, 10)
        pmax = np.percentile(region, 99)
        if pmax - pmin < 1e-8:
            continue
        normed = np.clip((amap - pmin) / (pmax - pmin), 0.0, 1.0)
        amap_norm = np.where(m > 0.5, normed, amap_norm)
    _pixel_overlay(raw_img, amap_norm, alpha, out_path)


def save_selected_centers(raw_img, anomaly_map, node_masks, graph_builder, out_path, part_names, n_per=3):
    """Overlay anomaly centers on the original image."""
    import matplotlib.lines as mlines
    from PIL import Image as PILImage

    fig, ax = plt.subplots(1, 1, figsize=(3, 3), dpi=150)
    ax.imshow(raw_img)
    amap_np = anomaly_map[0, 0].cpu().numpy()

    # Scale factors from 64×64 anomaly map to 256×256 image
    H_img, W_img = 256, 256
    H_am, W_am = 64, 64
    sy, sx = H_img / H_am, W_img / W_am

    markers = ['o', 's', '^', 'D', 'v']
    for p in range(5):
        mask = node_masks[0, p:p+1]   # (1, 64, 64)
        try:
            centers_idx = compute_centers(graph_builder, anomaly_map, mask, n=n_per)
        except Exception:
            continue
        if centers_idx is None or centers_idx.numel() == 0:
            continue
        cy = (centers_idx // W_am).float().cpu().numpy() * sy
        cx = (centers_idx % W_am).float().cpu().numpy() * sx
        ax.scatter(cx, cy, marker=markers[p], s=80, edgecolors='white', linewidths=0.8,
                   facecolors=PART_COLORS_5[p], label=part_names[p], zorder=5)

    ax.axis('off')
    legend = ax.legend(loc='upper right', fontsize=7, framealpha=0.7, markerscale=0.7)
    legend.get_frame().set_linewidth(0.5)
    plt.tight_layout(pad=0)
    fig.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def save_part_evidence(evidence_scores, gt_seq, pred_seq, evidence_type, out_path, part_names):
    """Horizontal bar chart of per-part evidence scores."""
    order = part_names
    vals = []
    for i, name in enumerate(order):
        vals.append({'name': name, 'score': evidence_scores[i],
                     'in_gt': (i + 1) in gt_seq,
                     'in_pred': (i + 1) in pred_seq})

    names = [v['name'] for v in vals]
    scores = [max(v['score'], 0) for v in vals]
    colors = []
    for v in vals:
        if v['in_gt'] and v['in_pred']:
            colors.append('#2E86AB')       # both: blue
        elif v['in_gt']:
            colors.append('#A23B72')       # GT only: purple-red
        elif v['in_pred']:
            colors.append('#F18F01')       # pred only: orange
        else:
            colors.append('#CCCCCC')       # neither: grey

    fig, ax = plt.subplots(1, 1, figsize=(4, 1.6), dpi=150)
    bars = ax.barh(names, scores, color=colors, edgecolor='white', linewidth=0.5)
    ax.invert_yaxis()
    ax.set_xlabel('Evidence Score', fontsize=8)
    ax.tick_params(axis='y', labelsize=8)
    ax.tick_params(axis='x', labelsize=7)
    ax.set_xlim(0, max(max(scores) * 1.25, 0.01))

    legend_elements = [
        mpatches.Patch(facecolor='#2E86AB', label='GT & Pred'),
        mpatches.Patch(facecolor='#A23B72', label='GT only'),
        mpatches.Patch(facecolor='#F18F01', label='Pred only'),
        mpatches.Patch(facecolor='#CCCCCC', label='Neither'),
    ]
    ax.legend(handles=legend_elements, fontsize=6, loc='lower right', framealpha=0.6)

    title = f'Evidence: {evidence_type}'
    ax.set_title(title, fontsize=8, fontweight='bold')
    plt.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)


def save_metadata(meta, out_path):
    with open(out_path, 'w') as f:
        json.dump(meta, f, indent=2)


# ================================================================
#  Case selection from JSONL
# ================================================================

def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def select_cases(dpgg_records, tsom_records):
    """Select up to MAX_PER_TYPE interesting comparison cases."""
    assert len(dpgg_records) == len(tsom_records), "JSONL lengths must match"
    n = len(dpgg_records)

    def _make_key(rec):
        return rec['image_path']

    # Build lookup by image_path
    tsom_by_path = {r['image_path']: r for r in tsom_records}

    buckets = {k: [] for k in CASE_TYPES}

    for i, dr in enumerate(dpgg_records):
        tr = tsom_by_path.get(dr['image_path'])
        if tr is None:
            continue
        K = dr.get('K', 0)
        dpgg_ok = dr.get('sequence_correct', False)
        dpgg_fs = dr.get('first_step_correct', False)
        tsom_ok = tr.get('sequence_correct', False)
        tsom_fs = tr.get('first_step_correct', False)
        dpgg_set = set(dr.get('pred_seq', [])) == set(dr.get('gt_seq', []))
        dpgg_partial = len(set(dr.get('pred_seq', [])) & set(dr.get('gt_seq', []))) > 0

        # 1. sequence_recovery_success: DPGG correct, TSOM wrong, K>=2
        if dpgg_ok and not tsom_ok and K >= 2:
            buckets['sequence_recovery_success'].append((i, dr, tr))

        # 2. first_step_recovery_success: DPGG FS correct, TSOM FS wrong, K>=3
        if dpgg_fs and not tsom_fs and K >= 3:
            buckets['first_step_recovery_success'].append((i, dr, tr))

        # 3. deep_sequence_case: K==5, DPGG FS correct or set correct
        if K == 5 and (dpgg_fs or dpgg_set):
            buckets['deep_sequence_case'].append((i, dr, tr))

        # 4. failure_case: DPGG wrong, but partially correct set
        if not dpgg_ok and dpgg_partial:
            buckets['failure_case'].append((i, dr, tr))

    selected = {}
    for ct in CASE_TYPES:
        candidates = buckets[ct]
        # Sort: prefer higher K, then by sample_id
        candidates.sort(key=lambda x: (-x[1].get('K', 0), x[0]))
        selected[ct] = candidates[:MAX_PER_TYPE]
        print(f"  {ct}: {len(candidates)} candidates → selected {len(selected[ct])}")
    return selected


# ================================================================
#  Main processing
# ================================================================

def main():
    parser = argparse.ArgumentParser(description='DPGG Qualitative Visualization')
    parser.add_argument('--dpgg_config', required=True)
    parser.add_argument('--dpgg_checkpoint', required=True)
    parser.add_argument('--dpgg_jsonl', required=True)
    parser.add_argument('--tsom_jsonl', required=True)
    parser.add_argument('--dataset', required=True, choices=['facial_components', 'facial_attributes'])
    parser.add_argument('--data_dir', default='./data')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--seed', type=int, default=777)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ---- Load JSONL ----
    print("Loading predictions JSONL ...")
    dpgg_recs = load_jsonl(args.dpgg_jsonl)
    tsom_recs = load_jsonl(args.tsom_jsonl)
    print(f"  DPGG: {len(dpgg_recs)} samples  TSOM: {len(tsom_recs)} samples")

    # ---- Select cases ----
    print("\nSelecting cases ...")
    selected = select_cases(dpgg_recs, tsom_recs)

    # ---- Build DPGG model ----
    print("\nBuilding DPGG model ...")
    cfg = Config(args.dpgg_config)
    model = build_model(cfg)
    ckpt = torch.load(args.dpgg_checkpoint, map_location='cpu')
    # Handle different checkpoint key formats
    if 'best_state_dict_fixed' in ckpt:
        state = ckpt['best_state_dict_fixed']
    elif 'state_dict' in ckpt:
        state = ckpt['state_dict']
    else:
        raise KeyError(f"Unknown checkpoint keys: {list(ckpt.keys())}")
    model.load_state_dict(state, strict=False)
    model.cuda().eval()
    print("  Model loaded.")

    # ---- Wrap graph cross-attentions for evidence capture ----
    wrappers = _wrap_graph_attentions(model)
    print(f"  Wrapped {len(wrappers)} graph cross-attention layers for weight capture.")

    # ---- Dataset ----
    from datasets.dataset import SeqDeepFakeDataset
    mask_dir = getattr(cfg, 'mask_dir', None)
    use_mask = mask_dir is not None and (
        getattr(cfg, 'use_bayar_branch', False)
        or getattr(cfg, 'use_graph_branch', False)
    )
    if use_mask and not os.path.isdir(mask_dir):
        local_mask = os.path.join(args.data_dir, args.dataset, 'masks')
        if os.path.isdir(local_mask):
            mask_dir = local_mask
        else:
            use_mask = False
    ds = SeqDeepFakeDataset(
        cfg=cfg, mode='test', data_root=args.data_dir,
        dataset_name=args.dataset,
        mask_dir=mask_dir if use_mask else None,
        use_reverse_prediction=getattr(cfg, 'use_reverse_prediction', False),
    )

    # Build index by image_path
    idx_by_path = {}
    for i in range(len(ds)):
        path = ds.data[i][0]
        idx_by_path[path] = i

    part_names = PART_NAMES_COMP if args.dataset == 'facial_components' else PART_NAMES_ATTR

    # ---- Process each selected case ----
    n_total = 0
    for case_type in CASE_TYPES:
        cases = selected[case_type]
        for rank, (orig_idx, dpgg_rec, tsom_rec) in enumerate(cases):
            img_path = dpgg_rec['image_path']
            ds_idx = idx_by_path.get(img_path)
            if ds_idx is None:
                print(f"  [SKIP] {img_path} not in dataset index")
                continue

            case_dir = os.path.join(args.output_dir, case_type, f"case_{rank+1:04d}")
            os.makedirs(case_dir, exist_ok=True)
            n_total += 1

            # ---- get dataset sample ----
            if use_mask:
                img_tensor, labels_t, node_masks = ds[ds_idx]
            else:
                img_tensor, labels_t = ds[ds_idx]
                node_masks = torch.zeros(1, 5, 64, 64)

            # Move to GPU
            img_cuda = img_tensor.unsqueeze(0).cuda() if img_tensor.dim() == 3 else img_tensor.cuda()
            if isinstance(node_masks, torch.Tensor):
                node_masks = node_masks.unsqueeze(0).cuda() if node_masks.dim() == 3 else node_masks.cuda()

            # ---- Forward pass (captures graph attention) ----
            # Create minimal caption for a single forward
            caption = cfg.PAD_token_id * torch.ones((1, cfg.max_position_embeddings), dtype=torch.long).cuda()
            cap_mask = torch.ones((1, cfg.max_position_embeddings), dtype=torch.bool).cuda()
            caption[:, 0] = cfg.SOS_token_id
            cap_mask[:, 0] = False

            with torch.no_grad():
                for step in range(cfg.max_position_embeddings - 1):
                    out_i = model(img_cuda, caption, cap_mask, node_masks=node_masks)
                    logits_i = out_i[:, step, :]
                    pred_id = torch.argmax(logits_i, dim=-1)
                    if pred_id[0] == cfg.EOS_token_id:
                        caption = caption[:, 1:]
                        caption = torch.where(caption == cfg.PAD_token_id, torch.zeros_like(caption), caption)
                        break
                    caption[:, step + 1] = pred_id[0]
                    cap_mask[:, step + 1] = False
                if caption.shape[1] == 6:
                    caption = caption[:, 1:]

            # ---- Compute analysis values ----
            F_fuse = compute_fusion_features(model, img_cuda)
            anomaly_map = compute_anomaly_map(model.graph_builder, F_fuse) if F_fuse is not None else None

            # Evidence scores (graph attention primary, anomaly fallback)
            node_masks_for_amap = node_masks
            if anomaly_map is not None:
                evidence_scores, evidence_type = compute_evidence_scores(
                    wrappers, anomaly_map, node_masks_for_amap)
            else:
                evidence_scores = [0.0] * 5
                evidence_type = "unavailable"

            # ---- Raw image ----
            raw_img = load_raw_image(img_path, size=256)

            # ---- Save images ----
            # 1. input.png
            save_input_image(raw_img, os.path.join(case_dir, 'input.png'))

            # 2a. raw_anomaly_overlay.png (global norm, hair-biased, reference only)
            if anomaly_map is not None:
                save_anomaly_overlay(raw_img, anomaly_map,
                                     os.path.join(case_dir, 'raw_anomaly_overlay.png'))
            # 2b. partwise_anomaly_overlay.png (per-part percentile norm)
            if anomaly_map is not None and use_mask:
                save_partwise_anomaly_overlay(raw_img, anomaly_map, node_masks_for_amap,
                                              os.path.join(case_dir, 'partwise_anomaly_overlay.png'))

            # 3. selected_centers.png
            if anomaly_map is not None and use_mask:
                save_selected_centers(raw_img, anomaly_map, node_masks_for_amap,
                                      model.graph_builder, os.path.join(case_dir, 'selected_centers.png'),
                                      part_names)
            else:
                raw_img.save(os.path.join(case_dir, 'selected_centers.png'))

            # 4. part_evidence.png
            save_part_evidence(evidence_scores, dpgg_rec['gt_seq'], dpgg_rec['pred_seq'],
                               evidence_type, os.path.join(case_dir, 'part_evidence.png'),
                               part_names)

            # 5. metadata.json
            meta = {
                'sample_id': dpgg_rec['sample_id'],
                'image_path': img_path,
                'dataset': args.dataset,
                'K': dpgg_rec['K'],
                'gt_seq': dpgg_rec['gt_seq'],
                'dpgg_pred_seq': dpgg_rec['pred_seq'],
                'tsom_pred_seq': tsom_rec['pred_seq'],
                'dpgg_error_type': dpgg_rec['error_type'],
                'tsom_error_type': tsom_rec['error_type'],
                'dpgg_first_step_correct': dpgg_rec['first_step_correct'],
                'tsom_first_step_correct': tsom_rec['first_step_correct'],
                'case_type': case_type,
                'raw_anomaly_overlay_note': 'global percentile [70,99.5] norm (NPR hair-biased, reference only)',
                'partwise_anomaly_overlay_note': 'per-part percentile [10,99] norm',
                'evidence_score_type': evidence_type,
            }
            save_metadata(meta, os.path.join(case_dir, 'metadata.json'))

            print(f"  [{case_type}] case_{rank+1:04d}: K={dpgg_rec['K']} gt={dpgg_rec['gt_seq']} dpgg={dpgg_rec['pred_seq']}")

    print(f"\nSaved {n_total} cases to {args.output_dir}")


if __name__ == '__main__':
    main()
