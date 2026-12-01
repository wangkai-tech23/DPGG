"""
可视化 mask 质量检查工具。

将原图与 5 通道 mask (hair, nose, eye, eyebrow, lip) 叠加显示，
方便检查 mask 是否与图像人脸区域对齐。

用法:
    cd SeqDeepFake
    python tools/visualize_masks.py \
        --data_dir ./data \
        --dataset_name facial_components \
        --mask_dir ./data/facial_components/masks \
        --output_dir ./mask_vis \
        --num_samples 20

    # 指定某张图片
    python tools/visualize_masks.py \
        --data_dir ./data \
        --dataset_name facial_components \
        --mask_dir ./data/facial_components/masks \
        --output_dir ./mask_vis \
        --image_path facial_components/images/train/hair-nose-lip-eye/185343.jpg
"""

import os
import sys
import argparse
import random
import numpy as np
from PIL import Image
import pandas as pd

# 5 通道定义及可视化颜色 (R, G, B)
NODE_NAMES = ['hair', 'nose', 'eye', 'eyebrow', 'lip']
NODE_COLORS = [
    (255, 0, 0),      # hair:    红色
    (0, 255, 0),      # nose:    绿色
    (0, 0, 255),      # eye:     蓝色
    (255, 255, 0),    # eyebrow: 黄色
    (255, 0, 255),    # lip:     品红
]


def find_mask_path(img_path, mask_dir):
    """复现 dataset.py 中 _load_mask 的路径查找逻辑。"""
    # 尝试 1: 仅用文件名
    mask_rel = os.path.splitext(os.path.basename(img_path))[0] + '.npy'
    mask_path = os.path.join(mask_dir, mask_rel)
    if os.path.exists(mask_path):
        return mask_path

    # 尝试 2: 用子目录结构匹配
    parts = img_path.replace('\\', '/').split('/')
    for i in range(len(parts)):
        candidate = os.path.join(mask_dir, '/'.join(parts[i:]))
        candidate = os.path.splitext(candidate)[0] + '.npy'
        if os.path.exists(candidate):
            return candidate

    return None


def visualize_one(img_path_full, mask_path, output_path, alpha=0.4):
    """
    生成一张可视化图:
    - 左上: 原图
    - 右上: 全部 mask 叠加在原图上 (每个区域不同颜色)
    - 下方 5 格: 每个通道单独叠加

    布局: 3列 x 2行, 每格与原图等大
    """
    img = Image.open(img_path_full).convert('RGB')
    img_np = np.array(img)  # (H_orig, W_orig, 3)
    H_orig, W_orig = img_np.shape[:2]

    mask = np.load(mask_path)  # (5, 64, 64)

    # ---- 生成每个通道的叠加图 ----
    per_channel = []
    combined_overlay = img_np.copy().astype(np.float32)

    for ch in range(5):
        m = mask[ch]  # (64, 64), 0/1

        # 上采样到原图大小
        m_pil = Image.fromarray((m * 255).astype(np.uint8), mode='L')
        m_resized = np.array(m_pil.resize((W_orig, H_orig), Image.NEAREST)) / 255.0  # (H, W)

        # 单通道叠加
        color = np.array(NODE_COLORS[ch], dtype=np.float32)
        overlay = img_np.copy().astype(np.float32)
        mask_3d = m_resized[:, :, None] * color[None, None, :]
        overlay = overlay * (1 - alpha * m_resized[:, :, None]) + mask_3d * alpha
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)
        per_channel.append(overlay)

        # 组合叠加
        combined_overlay = combined_overlay * (1 - alpha * m_resized[:, :, None]) + mask_3d * alpha

    combined_overlay = np.clip(combined_overlay, 0, 255).astype(np.uint8)

    # ---- 拼接成大图: 3 列 x 2 行 ----
    cell_w, cell_h = W_orig, H_orig
    canvas = np.ones((cell_h * 2 + 60, cell_w * 3 + 20, 3), dtype=np.uint8) * 255

    # 添加标题区域 (简单用白底, 标题在文件名中体现)
    # Row 0: 原图 | 组合叠加 | 空白(统计)
    canvas[0:cell_h, 0:cell_w] = img_np
    canvas[0:cell_h, cell_w+10:cell_w*2+10] = combined_overlay

    # 在空白区域写统计信息 (用 PIL 写文字)
    from PIL import ImageDraw, ImageFont
    canvas_pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(canvas_pil)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    # 统计信息
    stats_x = cell_w * 2 + 20
    stats_y = 10
    draw.text((stats_x, stats_y), "Coverage Stats:", fill=(0, 0, 0), font=font)
    stats_y += 20
    total_pixels = mask.shape[1] * mask.shape[2]
    for ch in range(5):
        coverage = mask[ch].sum() / total_pixels * 100
        color = NODE_COLORS[ch]
        text = f"{NODE_NAMES[ch]:>8s}: {coverage:5.2f}%"
        draw.text((stats_x, stats_y), text, fill=color, font=font)
        stats_y += 18
    draw.text((stats_x, stats_y + 10), f"Mask shape: {mask.shape}", fill=(0, 0, 0), font=font)
    draw.text((stats_x, stats_y + 28), f"Values: {np.unique(mask)}", fill=(0, 0, 0), font=font)

    canvas = np.array(canvas_pil)

    # Row 1: 5 个单通道 (只放前 3 个)
    y_offset = cell_h + 30
    # 标签
    canvas_pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(canvas_pil)

    for ch in range(min(3, 5)):
        x_off = ch * (cell_w + 10)
        canvas[y_offset:y_offset + cell_h, x_off:x_off + cell_w] = per_channel[ch]
        draw.text((x_off + 5, y_offset - 18), NODE_NAMES[ch], fill=NODE_COLORS[ch], font=font)

    canvas = np.array(canvas_pil)

    # 如果有第 4、5 通道, 追加一行
    if len(per_channel) > 3:
        extra_row = np.ones((cell_h + 30, cell_w * 3 + 20, 3), dtype=np.uint8) * 255
        extra_pil = Image.fromarray(extra_row)
        extra_draw = ImageDraw.Draw(extra_pil)
        for ch in range(3, 5):
            x_off = (ch - 3) * (cell_w + 10)
            extra_row[30:30 + cell_h, x_off:x_off + cell_w] = per_channel[ch]
            extra_draw.text((x_off + 5, 10), NODE_NAMES[ch], fill=NODE_COLORS[ch], font=font)
        extra_row = np.array(extra_pil)
        canvas = np.vstack([canvas, extra_row])

    # 添加顶部标题
    title_bar = np.ones((30, canvas.shape[1], 3), dtype=np.uint8) * 255
    title_pil = Image.fromarray(title_bar)
    title_draw = ImageDraw.Draw(title_pil)
    short_path = os.path.basename(img_path_full)
    title_draw.text((5, 5), f"Image: {short_path}  |  Original  |  All masks combined", fill=(0, 0, 0), font=font)
    title_bar = np.array(title_pil)
    canvas = np.vstack([title_bar, canvas])

    # 保存
    Image.fromarray(canvas).save(output_path, quality=95)


def get_all_image_paths(data_dir, dataset_name):
    """从 CSV 获取所有图片路径。"""
    all_paths = []
    annotations_dir = os.path.join(data_dir, dataset_name, 'annotations')
    for split in ['train', 'val', 'test']:
        csv_path = os.path.join(annotations_dir, f'{split}.csv')
        if os.path.exists(csv_path):
            info = pd.read_csv(csv_path)
            for path in info['file_path'].tolist():
                all_paths.append(path)
    return all_paths


def main():
    parser = argparse.ArgumentParser(description='Visualize 5-channel face masks')
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--dataset_name', type=str, default='facial_components')
    parser.add_argument('--mask_dir', type=str, default='./data/facial_components/masks')
    parser.add_argument('--output_dir', type=str, default='./mask_vis')
    parser.add_argument('--num_samples', type=int, default=20,
                        help='Number of random samples to visualize')
    parser.add_argument('--image_path', type=str, default=None,
                        help='Specific image relative path (from CSV), e.g. facial_components/images/train/hair/123.jpg')
    parser.add_argument('--alpha', type=float, default=0.4,
                        help='Mask overlay transparency (0=invisible, 1=opaque)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.image_path:
        # 单张指定图片
        img_full = os.path.join(args.data_dir, args.image_path)
        mask_path = find_mask_path(img_full, args.mask_dir)
        if mask_path is None:
            print(f"ERROR: Mask not found for {img_full}")
            sys.exit(1)
        out_name = os.path.splitext(os.path.basename(args.image_path))[0] + '_vis.jpg'
        out_path = os.path.join(args.output_dir, out_name)
        visualize_one(img_full, mask_path, out_path, args.alpha)
        print(f"Saved: {out_path}")
    else:
        # 随机采样
        all_paths = get_all_image_paths(args.data_dir, args.dataset_name)
        if len(all_paths) == 0:
            print("ERROR: No images found in CSV files")
            sys.exit(1)

        samples = random.sample(all_paths, min(args.num_samples, len(all_paths)))
        print(f"Visualizing {len(samples)} samples...")

        ok, fail = 0, 0
        for rel_path in samples:
            img_full = os.path.join(args.data_dir, rel_path)
            mask_path = find_mask_path(img_full, args.mask_dir)

            if mask_path is None:
                print(f"  SKIP (no mask): {rel_path}")
                fail += 1
                continue

            out_name = os.path.splitext(os.path.basename(rel_path))[0] + '_vis.jpg'
            out_path = os.path.join(args.output_dir, out_name)
            try:
                visualize_one(img_full, mask_path, out_path, args.alpha)
                ok += 1
            except Exception as e:
                print(f"  ERROR: {rel_path}: {e}")
                fail += 1

        print(f"\nDone! Saved {ok} images to {args.output_dir}, failed {fail}")


if __name__ == '__main__':
    main()
