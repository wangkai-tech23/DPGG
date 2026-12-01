"""
BayarConv layer for noise-sensitive feature extraction.

The BayarConv constraint enforces that the sum of ALL weights in each kernel
(including the center) equals zero, i.e.:

    center_weight = -sum(all other weights)

This makes every filter a strict high-pass / prediction-error filter that
suppresses smooth image content and highlights manipulation artifacts.

Reference: Bayar & Stamm, "A Deep Learning Approach to Universal Image
Manipulation Detection Using a New Convolutional Layer", IH&MMSec 2016.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BayarConv2d(nn.Module):
    """
    Constrained convolutional layer for noise extraction.

    Strict Bayar constraint:
      - Non-center weights are freely learnable.
      - In forward(), the center weight is recomputed as
        w[c,c] = -sum(w[i,j] for all (i,j) != (c,c))
        so that sum(all weights) = 0 for every (out_ch, in_ch) slice.
    """

    def __init__(self, in_channels=3, out_channels=32, kernel_size=5, padding=2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding

        # Learnable weights — the center position will be overwritten in forward()
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.01
        )

        self.bias = nn.Parameter(torch.zeros(out_channels))

        # Center position
        self.center = kernel_size // 2

    def forward(self, x):
        """
        BayarConv前向: 通过约束使每个滤波器成为严格的高通/预测残差滤波器.

        Args:
            x: (B, 3, H, W) -- 输入RGB图像, 如 (B, 3, 256, 256)
        Returns:
            (B, 32, H, W) -- 噪声残差特征, 如 (B, 32, 256, 256)
        """
        # 构建中心掩码: 除中心位置外全为1
        center_mask = torch.ones_like(self.weight)
        # center_mask: (32, 3, 5, 5) -- 全1
        center_mask[:, :, self.center, self.center] = 0
        # center_mask[..., 2, 2] = 0 -- 中心位置置0

        # 保留非中心权重, 中心位置清零
        weight_no_center = self.weight * center_mask
        # weight_no_center: (32, 3, 5, 5) -- 中心=0, 其余=可学习权重

        # 计算中心权重 = -sum(非中心权重), 使整个核的权重和为0
        center_val = -weight_no_center.sum(dim=[2, 3], keepdim=True)
        # center_val: (32, 3, 1, 1) -- 每个(输出通道, 输入通道)对应一个值

        # 将center_val放回中心位置: 非中心处不变, 中心处=center_val
        weight_constrained = weight_no_center + center_val * (1 - center_mask)
        # weight_constrained: (32, 3, 5, 5)
        # 约束: sum(weight_constrained) = 0, 即严格的高通滤波器
        # 效果: 抑制低频语义内容, 只保留像素间的预测残差(操纵痕迹)

        return F.conv2d(x, weight_constrained, self.bias, padding=self.padding)
        # 输出: (B, 32, 256, 256) -- 每个通道是一种残差模式的响应
