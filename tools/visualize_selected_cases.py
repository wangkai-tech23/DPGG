#!/usr/bin/env python3
"""Quick visualization of hand-picked cases (no-hair GT, K=4)."""
import os, sys, json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image as PILImage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_ROOT))

from models.configuration import Config
from models import build_model

# ---- Cases ----
CASES = [
    {
        'name': 'seq_recovery_111834',
        'path': './data/facial_components/images/test/eyebrow-hair-eye-lip/111834.jpg',
        'gt': [3, 5, 2, 4],
        'dpgg_pred': [3, 5, 2, 4],
        'tsom_pred': [4, 5, 3, 2],
        'K': 4,
        'case_type': 'sequence_recovery_success',
    },
    {
        'name': 'first_step_020545',
        'path': './data/facial_components/images/test/eyebrow-hair-eye-lip/020545.jpg',
        'gt': [3, 5, 2, 4],
        'dpgg_pred': [3, 5, 2, 4],
        'tsom_pred': [5, 1, 2, 3, 4],
        'K': 4,
        'case_type': 'first_step_recovery_success',
    },
    {
        'name': 'seq_recovery_104503',
        'path': './data/facial_components/images/test/eyebrow-hair-eye-lip/104503.jpg',
        'gt': [3, 5, 2, 4],
        'dpgg_pred': [3, 5, 2, 4],
        'tsom_pred': [3, 5, 1, 4],
        'K': 4,
        'case_type': 'sequence_recovery_success',
    },
    {
        'name': 'deep_seq_069868',
        'path': './data/facial_components/images/test/eyebrow-hair-eye-lip/069868.jpg',
        'gt': [3, 5, 2, 4],
        'dpgg_pred': [3, 5, 4],
        'tsom_pred': [2, 5, 4],
        'K': 4,
        'case_type': 'deep_sequence_case',
    },
]

PART_NAMES = ['hair', 'nose', 'eye', 'eyebrow', 'lip']
PART_COLORS = ['#C4956A', '#E8B4B8', '#9B7EC4', '#8B6914', '#D94A4A']


# ---- Graph attention wrapper ----
class GraphAttentionCapture(nn.Module):
    def __init__(self, mha_module):
        super().__init__()
        self.mha = mha_module
        self.last_weights = None

    def forward(self, query, key, value, **kwargs):
        out, weights = self.mha(query, key, value,
                                need_weights=True, average_attn_weights=True, **kwargs)
        self.last_weights = weights.detach().cpu() if weights is not None else None
        return out, None


# ---- Helpers ----
def load_raw_image(path, size=256):
    img = PILImage.open(path).convert('RGB')
    return img.resize((size, size), PILImage.BICUBIC)


def compute_evidence(wrappers, F_fuse, node_masks):
    all_w = [w.last_weights for w in wrappers if w.last_weights is not None]
    if all_w:
        avg = torch.stack(all_w, dim=0).mean(dim=0).mean(dim=1)
        return [float(avg[0, p].item()) for p in range(5)], 'graph_attention'
    # fallback
    scores = []
    amap = torch.sigmoid(F_fuse[:, :1])
    for p in range(5):
        m = node_masks[0, p]
        area = m.sum().clamp(min=1)
        scores.append(float((amap[0, 0] * m).sum() / area))
    return scores, 'part_anomaly_score'


def _pixel_overlay(raw_img, amap_norm, alpha, out_path):
    """Core: colormap + quadratic-alpha blend onto raw_img."""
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


def save_overlay(raw_img, anomaly_map, out_path, alpha=0.65):
    """Raw pixel-level anomaly heatmap (global percentile normalization).

    This uses a single vmin/vmax across the whole image.  Because NPR
    residuals are naturally stronger in high-texture regions (hair), the
    raw overlay is often hair-dominated.  Kept for reference only.
    """
    amap = anomaly_map[0, 0].cpu().numpy().astype(np.float32)
    vmin = np.percentile(amap, 70)
    vmax = np.percentile(amap, 99.5)
    if vmax - vmin < 1e-8:
        vmin, vmax = np.percentile(amap, 50), np.percentile(amap, 99.9)
    amap_norm = np.clip((amap - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)
    _pixel_overlay(raw_img, amap_norm, alpha, out_path)


def save_partwise_overlay(raw_img, anomaly_map, node_masks, out_path, alpha=0.65):
    """Part-wise normalized anomaly overlay.

    The anomaly map is normalized independently inside each of the 5
    facial-part masks (percentile 10→99 within each mask).  This removes
    the global hair-texture bias and makes within-part contrast visible.
    """
    amap = anomaly_map[0, 0].cpu().numpy().astype(np.float32)  # (64, 64)
    masks = node_masks[0].cpu().numpy().astype(np.float32)      # (5, 64, 64)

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


def save_centers(raw_img, anomaly_map, node_masks, graph_builder, part_names, out_path):
    fig, ax = plt.subplots(1, 1, figsize=(3, 3), dpi=150)
    ax.imshow(raw_img)
    amap_np = anomaly_map[0, 0].cpu().numpy()
    H_am, W_am = 64, 64
    sy, sx = 256 / H_am, 256 / W_am
    markers = ['o', 's', '^', 'D', 'v']
    for p in range(5):
        mask = node_masks[0, p:p+1]
        try:
            with torch.no_grad():
                centers = graph_builder._select_topn(anomaly_map, mask, n=3)
        except Exception:
            continue
        if centers is None or centers.numel() == 0:
            continue
        cy = (centers // W_am).float().cpu().numpy() * sy
        cx = (centers % W_am).float().cpu().numpy() * sx
        ax.scatter(cx, cy, marker=markers[p], s=80, edgecolors='white', linewidths=0.8,
                   facecolors=PART_COLORS[p], label=part_names[p], zorder=5)
    ax.axis('off')
    leg = ax.legend(loc='upper right', fontsize=7, framealpha=0.7, markerscale=0.7)
    leg.get_frame().set_linewidth(0.5)
    plt.tight_layout(pad=0)
    fig.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def save_evidence_bar(evidence_scores, gt_seq, pred_seq, evidence_type, part_names, out_path):
    scores = [max(s, 0) for s in evidence_scores]
    names = part_names
    colors = []
    for i, name in enumerate(names):
        tok = i + 1
        in_gt = tok in gt_seq
        in_pred = tok in pred_seq
        if in_gt and in_pred:
            colors.append('#2E86AB')
        elif in_gt:
            colors.append('#A23B72')
        elif in_pred:
            colors.append('#F18F01')
        else:
            colors.append('#CCCCCC')

    fig, ax = plt.subplots(1, 1, figsize=(4, 1.6), dpi=150)
    ax.barh(names, scores, color=colors, edgecolor='white', linewidth=0.5)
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
    ax.set_title(f'Evidence: {evidence_type}', fontsize=8, fontweight='bold')
    plt.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)


# ---- Main ----
def main():
    cfg = Config('./configs/swin_base_graph.json')
    model = build_model(cfg)
    ckpt = torch.load('./pretrained/best_model_fixed-75.53.pt', map_location='cpu')
    state = ckpt.get('best_state_dict_fixed', ckpt.get('state_dict'))
    model.load_state_dict(state, strict=False)
    model.cuda().eval()

    wrappers = []
    for layer in model.decoder.layers:
        w = GraphAttentionCapture(layer.cross_attn_graph)
        w.to(next(layer.parameters()).device)
        layer.cross_attn_graph = w
        wrappers.append(w)

    # DDP init
    import torch.distributed as dist
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29599'
    if not dist.is_initialized():
        dist.init_process_group(backend='gloo', init_method='env://', world_size=1, rank=0)
    torch.cuda.set_device(0)

    # Dataset
    from datasets.dataset import SeqDeepFakeDataset
    ds = SeqDeepFakeDataset(cfg=cfg, mode='test', data_root='./data',
                            dataset_name='facial_components',
                            mask_dir='./data/facial_components/masks',
                            use_reverse_prediction=True)
    idx_by_path = {ds.data[i][0]: i for i in range(len(ds))}

    out_root = 'outputs/qualitative_no_hair_v1'
    os.makedirs(out_root, exist_ok=True)

    for case in CASES:
        case_dir = os.path.join(out_root, case['case_type'], case['name'])
        os.makedirs(case_dir, exist_ok=True)

        ds_idx = idx_by_path.get(case['path'])
        if ds_idx is None:
            print(f"SKIP: {case['path']} not found")
            continue

        img_tensor, labels, node_masks = ds[ds_idx]
        img_cuda = img_tensor.unsqueeze(0).cuda()
        node_masks = node_masks.unsqueeze(0).cuda()

        # Forward
        cap = cfg.PAD_token_id * torch.ones((1, cfg.max_position_embeddings), dtype=torch.long).cuda()
        cmask = torch.ones((1, cfg.max_position_embeddings), dtype=torch.bool).cuda()
        cap[:, 0] = cfg.SOS_token_id
        cmask[:, 0] = False

        with torch.no_grad():
            for i in range(cfg.max_position_embeddings - 1):
                out = model(img_cuda, cap, cmask, node_masks=node_masks)
                pid = torch.argmax(out[:, i, :], dim=-1)
                if pid[0] == cfg.EOS_token_id:
                    cap = cap[:, 1:]
                    cap = torch.where(cap == cfg.PAD_token_id, torch.zeros_like(cap), cap)
                    break
                cap[:, i + 1] = pid[0]
                cmask[:, i + 1] = False
            if cap.shape[1] == 6:
                cap = cap[:, 1:]

        # F_fuse & anomaly_map
        with torch.no_grad():
            shallow, s2, s3, s4 = model.backbone.forward_multiscale(img_cuda)
            noise = model.noise_extractor(img_cuda)
            shallow_2d = shallow.view(1, 64, 64, 96).permute(0, 3, 1, 2)
            F_fuse = model.feature_fusion(noise, shallow_2d)
            anomaly_map = torch.sigmoid(model.graph_builder.score_conv(F_fuse))

        evidence_scores, evidence_type = compute_evidence(wrappers, F_fuse, node_masks)

        raw_img = load_raw_image(case['path'])

        # Save
        raw_img.save(os.path.join(case_dir, 'input.png'))
        save_overlay(raw_img, anomaly_map,
                     os.path.join(case_dir, 'raw_anomaly_overlay.png'))
        save_partwise_overlay(raw_img, anomaly_map, node_masks,
                              os.path.join(case_dir, 'partwise_anomaly_overlay.png'))
        save_centers(raw_img, anomaly_map, node_masks, model.graph_builder,
                     PART_NAMES, os.path.join(case_dir, 'selected_centers.png'))
        save_evidence_bar(evidence_scores, case['gt'], case['dpgg_pred'],
                          evidence_type, PART_NAMES,
                          os.path.join(case_dir, 'part_evidence.png'))

        meta = {
            'image_path': case['path'],
            'gt_seq': case['gt'],
            'dpgg_pred_seq': case['dpgg_pred'],
            'tsom_pred_seq': case['tsom_pred'],
            'K': case['K'],
            'case_type': case['case_type'],
            'dpgg_first_step_correct': case['dpgg_pred'][0] == case['gt'][0] if case['dpgg_pred'] else False,
            'tsom_first_step_correct': case['tsom_pred'][0] == case['gt'][0] if case['tsom_pred'] else False,
            'raw_anomaly_overlay_note': 'global percentile normalization (hair-biased, reference only)',
            'partwise_anomaly_overlay_note': 'per-part percentile [10,99] normalization',
            'evidence_score_type': evidence_type,
        }
        with open(os.path.join(case_dir, 'metadata.json'), 'w') as f:
            json.dump(meta, f, indent=2)

        print(f"✓ {case['name']}")

    print(f"\nDone → {out_root}")


if __name__ == '__main__':
    main()
