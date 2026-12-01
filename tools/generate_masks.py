"""
Offline mask generation using SegFace model.

Generates 5-channel binary masks for each image in the SeqDeepFake dataset
using a pre-trained SegFace CelebAMask-HQ model.

For facial_components: hair, nose, eye, eyebrow, lip
For facial_attributes: bangs, eyeglasses, beard, smiling, young

Usage:
    cd SeqDeepFake

    # facial_components (default)
    python tools/generate_masks.py \
        --segface_root ../SegFace \
        --segface_ckpt pretrained/segface/swinb_celeba_256.pt \
        --data_dir ./data \
        --dataset_name facial_components \
        --output_dir ./data/facial_components/masks

    # facial_attributes
    python tools/generate_masks.py \
        --segface_root ../SegFace \
        --segface_ckpt pretrained/segface/swinb_celeba_256.pt \
        --data_dir ./data \
        --dataset_name facial_attributes \
        --output_dir ./data/facial_attributes/masks
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import pandas as pd


# CelebAMask-HQ 19-class labels (from SegFace/inference.py)
LABELS = [
    'background', 'neck', 'skin', 'cloth', 'l_ear', 'r_ear',
    'l_brow', 'r_brow', 'l_eye', 'r_eye', 'nose', 'mouth',
    'l_lip', 'u_lip', 'hair', 'eye_g', 'hat', 'ear_r', 'neck_l'
]
name_to_idx = {name: idx for idx, name in enumerate(LABELS)}

# 5-node mapping for facial_components: semantic groups -> class indices
NODE_NAMES = ['hair', 'nose', 'eye', 'eyebrow', 'lip']
NODE_MAPPING = {
    'hair':    [name_to_idx['hair']],
    'nose':    [name_to_idx['nose']],
    'eye':     [name_to_idx['l_eye'], name_to_idx['r_eye']],
    'eyebrow': [name_to_idx['l_brow'], name_to_idx['r_brow']],
    'lip':     [name_to_idx['u_lip'], name_to_idx['l_lip'], name_to_idx['mouth']],
}

# 5-node mapping for facial_attributes
NODE_NAMES_ATTR = ['bangs', 'eyeglasses', 'beard', 'smiling', 'young']
NODE_MAPPING_ATTR = {
    'bangs':      [name_to_idx['hair']],
    'eyeglasses': [name_to_idx['l_eye'], name_to_idx['r_eye'], name_to_idx['eye_g'],
                   name_to_idx['l_brow'], name_to_idx['r_brow']],  # + skin in eye-brow y range
    'beard':      [],  # skin below nose bottom, handled in function
    'smiling':    [name_to_idx['u_lip'], name_to_idx['l_lip'], name_to_idx['mouth']],
    'young':      [name_to_idx['skin'], name_to_idx['neck']],
}


def load_segface_model(segface_root, ckpt_path, device, resolution=256):
    """Load pre-trained SegFace model."""
    sys.path.insert(0, segface_root)

    # Patch swin_b to skip downloading ImageNet weights (we load SegFace ckpt anyway)
    import torchvision.models as tv_models
    _original_swin_b = tv_models.swin_b
    def _swin_b_no_pretrain(**kwargs):
        kwargs.pop('weights', None)
        return _original_swin_b(weights=None, **kwargs)
    tv_models.swin_b = _swin_b_no_pretrain

    # Also patch the import inside segface_celeb module
    import torchvision.models.swin_transformer as _swin_mod
    if hasattr(_swin_mod, 'swin_b'):
        _swin_mod_orig = _swin_mod.swin_b
    import network.models.segface_celeb as _sc_mod
    _sc_mod.swin_b = _swin_b_no_pretrain

    from network import get_model
    model = get_model(
        backbone='segface_celeb',
        input_resolution=resolution,
        model='swin_base'
    )

    # Restore
    tv_models.swin_b = _original_swin_b

    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    # Handle different checkpoint formats
    if 'state_dict_backbone' in checkpoint:
        state_dict = checkpoint['state_dict_backbone']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint

    # Remove 'module.' prefix if present (from DDP)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v

    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
    if missing:
        print(f"  Missing keys ({len(missing)}): {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"  Unexpected keys ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")

    model = model.to(device)
    model.eval()
    return model


def parsing_to_node_masks(parsing, num_nodes=5):
    """
    Convert a pixel-wise parsing map to 5-channel binary masks.

    Args:
        parsing: (H, W) numpy array, each pixel value in [0, 18]
        num_nodes: number of semantic nodes (5)

    Returns:
        masks: (num_nodes, H, W) binary numpy array
    """
    H, W = parsing.shape
    masks = np.zeros((num_nodes, H, W), dtype=np.float32)

    for node_idx, node_name in enumerate(NODE_NAMES):
        class_indices = NODE_MAPPING[node_name]
        for cls_idx in class_indices:
            masks[node_idx] = np.maximum(masks[node_idx], (parsing == cls_idx).astype(np.float32))

    return masks


def parsing_to_node_masks_attr(parsing, num_nodes=5):
    """
    Convert a pixel-wise parsing map to 5-channel binary masks for facial_attributes.

    Channels: bangs, eyeglasses, beard, smiling, young
    Special spatial processing:
      - bangs: hair pixels in upper 1/3 of image only
      - eyeglasses: l_eye + r_eye + eye_g + l_brow + r_brow + skin within eye-brow y range
      - beard: skin below nose bottom (mustache + chin + jaw, no mouth)
      - smiling: u_lip + l_lip only
      - young: skin + neck (full face)

    Args:
        parsing: (H, W) numpy array, each pixel value in [0, 18]
        num_nodes: number of semantic nodes (5)

    Returns:
        masks: (num_nodes, H, W) binary numpy array
    """
    H, W = parsing.shape
    masks = np.zeros((num_nodes, H, W), dtype=np.float32)

    # Channel 0: bangs — hair in upper 1/3 only
    hair_mask = (parsing == name_to_idx['hair']).astype(np.float32)
    y_cutoff_bangs = H // 3
    hair_mask[y_cutoff_bangs:, :] = 0
    masks[0] = hair_mask

    # Channel 1: eyeglasses — l_eye + r_eye + eye_g + l_brow + r_brow + skin in eye-brow y range
    for cls_idx in NODE_MAPPING_ATTR['eyeglasses']:
        masks[1] = np.maximum(masks[1], (parsing == cls_idx).astype(np.float32))
    eye_brow_ys = np.where(masks[1] > 0)[0]
    if len(eye_brow_ys) > 0:
        y_min_eb = int(eye_brow_ys.min())
        y_max_eb = int(eye_brow_ys.max())
        skin_mask_eg = (parsing == name_to_idx['skin']).astype(np.float32)
        skin_mask_eg[:y_min_eb, :] = 0
        skin_mask_eg[y_max_eb + 1:, :] = 0
        masks[1] = np.maximum(masks[1], skin_mask_eg)

    # Channel 2: beard — skin below nose bottom (mustache + chin + jaw)
    nose_mask = (parsing == name_to_idx['nose']).astype(np.float32)
    nose_ys = np.where(nose_mask > 0)[0]
    if len(nose_ys) > 0:
        y_nose_bottom = int(nose_ys.max())
    else:
        y_nose_bottom = H // 2
    skin_mask_beard = (parsing == name_to_idx['skin']).astype(np.float32)
    skin_mask_beard[:y_nose_bottom, :] = 0
    masks[2] = skin_mask_beard

    # Channel 3: smiling — u_lip + l_lip only
    for cls_idx in NODE_MAPPING_ATTR['smiling']:
        masks[3] = np.maximum(masks[3], (parsing == cls_idx).astype(np.float32))

    # Channel 4: young — skin + neck (full face, no truncation)
    for cls_idx in NODE_MAPPING_ATTR['young']:
        masks[4] = np.maximum(masks[4], (parsing == cls_idx).astype(np.float32))

    return masks


def get_image_paths(data_dir, dataset_name):
    """Get all unique image paths from train/val/test CSVs."""
    all_paths = set()
    annotations_dir = os.path.join(data_dir, dataset_name, 'annotations')

    for split in ['train', 'val', 'test']:
        csv_path = os.path.join(annotations_dir, f'{split}.csv')
        if os.path.exists(csv_path):
            info = pd.read_csv(csv_path)
            for path in info['file_path'].tolist():
                full_path = os.path.join(data_dir, path)
                all_paths.add((full_path, path))

    return sorted(all_paths, key=lambda x: x[1])


def main():
    parser = argparse.ArgumentParser(description='Generate SegFace masks for SeqDeepFake')
    parser.add_argument('--segface_root', type=str, required=True,
                        help='Path to SegFace project root')
    parser.add_argument('--segface_ckpt', type=str, required=True,
                        help='Path to SegFace checkpoint')
    parser.add_argument('--segface_resolution', type=int, default=256,
                        help='SegFace input resolution (must match checkpoint training resolution)')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='SeqDeepFake data directory')
    parser.add_argument('--dataset_name', type=str, default='facial_components')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for masks')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--mask_size', type=int, default=64,
                        help='Spatial size of output masks (default: 64)')
    args = parser.parse_args()

    res = args.segface_resolution
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"SegFace input resolution: {res}x{res}")

    # Select mask mapping based on dataset_name
    use_attr = 'attribute' in args.dataset_name
    if use_attr:
        mask_func = parsing_to_node_masks_attr
        print(f"Mask type: facial_attributes ({NODE_NAMES_ATTR})")
    else:
        mask_func = parsing_to_node_masks
        print(f"Mask type: facial_components ({NODE_NAMES})")

    # Load SegFace model
    print("Loading SegFace model...")
    model = load_segface_model(args.segface_root, args.segface_ckpt, device, resolution=res)
    print("Model loaded successfully.")

    # SegFace transform: resize to the checkpoint's training resolution
    segface_transform = transforms.Compose([
        transforms.Resize((res, res)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Get all image paths
    image_entries = get_image_paths(args.data_dir, args.dataset_name)
    print(f"Found {len(image_entries)} unique images")

    os.makedirs(args.output_dir, exist_ok=True)

    # Process images in batches
    skipped = 0
    generated = 0
    errors = 0

    # Filter out already-existing masks
    todo_entries = []
    for full_path, rel_path in image_entries:
        mask_rel = os.path.splitext(rel_path)[0] + '.npy'
        mask_path = os.path.join(args.output_dir, mask_rel)
        if os.path.exists(mask_path):
            skipped += 1
        else:
            todo_entries.append((full_path, rel_path, mask_path))

    print(f"To generate: {len(todo_entries)}, already existing: {skipped}")

    # Batch processing
    batch_size = args.batch_size
    with torch.no_grad():
        for batch_start in tqdm(range(0, len(todo_entries), batch_size), desc="Generating masks"):
            batch_entries = todo_entries[batch_start:batch_start + batch_size]

            # Load and transform images
            batch_tensors = []
            valid_entries = []
            for full_path, rel_path, mask_path in batch_entries:
                try:
                    image = Image.open(full_path).convert('RGB')
                    img_tensor = segface_transform(image)
                    batch_tensors.append(img_tensor)
                    valid_entries.append((full_path, rel_path, mask_path))
                except Exception as e:
                    print(f"\nError loading {full_path}: {e}")
                    errors += 1

            if not batch_tensors:
                continue

            # Stack into batch
            img_batch = torch.stack(batch_tensors, dim=0).to(device)  # (B, 3, res, res)
            bs = img_batch.shape[0]

            # SegFace forward: labels and datasets are unused in inference
            dummy_labels = {
                'segmentation': torch.zeros(bs, res, res, dtype=torch.long).to(device)
            }
            dummy_datasets = torch.zeros(bs, dtype=torch.long).to(device)

            seg_output = model(img_batch, dummy_labels, dummy_datasets)
            # seg_output: (B, 19, H', W') -> upsample to res x res
            seg_output = F.interpolate(
                seg_output, size=(res, res),
                mode='bilinear', align_corners=False
            )
            parsing_batch = torch.argmax(seg_output, dim=1).cpu().numpy()  # (B, res, res)

            # Process each image in batch
            for i, (full_path, rel_path, mask_path) in enumerate(valid_entries):
                parsing = parsing_batch[i]  # (res, res)

                # Convert to 5-channel node masks
                node_masks = mask_func(parsing)  # (5, res, res)

                # Downsample to target mask_size (64x64)
                node_masks_tensor = torch.from_numpy(node_masks).unsqueeze(0)  # (1, 5, res, res)
                node_masks_small = F.interpolate(
                    node_masks_tensor,
                    size=(args.mask_size, args.mask_size),
                    mode='nearest'
                )[0].numpy()  # (5, 64, 64)

                # Binarize after downsampling
                node_masks_small = (node_masks_small > 0.5).astype(np.float32)

                os.makedirs(os.path.dirname(mask_path), exist_ok=True)
                np.save(mask_path, node_masks_small)
                generated += 1

    print(f"\nDone! Generated: {generated}, skipped: {skipped}, errors: {errors}")
    print(f"Total mask files expected: {len(image_entries)}")

    # Verify count
    mask_count = 0
    for root, dirs, files in os.walk(args.output_dir):
        mask_count += sum(1 for f in files if f.endswith('.npy'))
    print(f"Total mask files on disk: {mask_count}")


if __name__ == '__main__':
    main()
