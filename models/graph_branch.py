"""
Graph branch components.

原始组件 (保留用于向后兼容):
  NoiseExtractor, FeatureFusion, MaskPooling

新增组件 (层级异常感知图构建器):
  GraphRelationLayer  -- 关系编码Transformer层
  AttentionPooling    -- 注意力加权池化 (n个token → 1个token)
  HierarchicalGraphBuilder -- 两级层级图构建器

新数据流:
  F_fuse (B, 256, 64, 64) + node_masks (B, 5, 64, 64)
    -> score_map (B, 1, 64, 64)               # 异常分数图
    -> 每个部位: top-n中心 -> 局部token -> 注意力池化
       -> Z_part (B, 5, 256)                   # 5个部位token
    -> 上下文区域: top-m中心 -> 局部token
       -> Z_ctx (B, m, 256)                    # m个上下文token
    -> token类型嵌入 + Transformer关系编码
       -> F_graph (B, 5+m, 256)                # 关系增强后的全局图特征
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .bayar_conv import BayarConv2d


def _build_strided_downsample(in_channels, out_channels, num_strides):
    """Build a Sequential of `num_strides` stride-2 conv-BN-ReLU blocks.

    Channels grow geometrically from in_channels to out_channels.
    For num_strides=1: in_channels -> out_channels in one stride-2 block.
    For num_strides=2: in_channels -> out_channels//2 -> out_channels (legacy default).
    """
    if num_strides < 1:
        raise ValueError(f"num_strides must be >= 1, got {num_strides}")

    layers = []
    cur_in = in_channels
    for i in range(num_strides):
        if i == num_strides - 1:
            cur_out = out_channels
        else:
            # Geometric growth: half the gap each step
            cur_out = max(in_channels, out_channels // (2 ** (num_strides - 1 - i)))
        layers += [
            nn.Conv2d(cur_in, cur_out, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(cur_out),
            nn.ReLU(inplace=True),
        ]
        cur_in = cur_out
    return nn.Sequential(*layers)


def _strides_for_target(target_size, input_size=256):
    """Number of stride-2 blocks needed to reach `target_size` from `input_size`."""
    ratio = input_size // target_size
    if ratio < 1 or (ratio & (ratio - 1)) != 0:
        raise ValueError(
            f"target_size={target_size} must divide input_size={input_size} by a power of 2.")
    n = 0
    while ratio > 1:
        ratio //= 2
        n += 1
    return n


class NoiseExtractor(nn.Module):
    """
    BayarConv followed by stride-2 conv blocks to downsample from 256x256 to target_size.

    For target_size=64 (default, log11 / Swin path):
      (B,3,256,256) -> BayarConv -> (B,32,256,256) -> stride-2 -> (B,64,128,128)
      -> stride-2 -> (B,128,64,64)

    For target_size=128 (β scheme, Xception path):
      (B,3,256,256) -> BayarConv -> (B,32,256,256) -> stride-2 -> (B,128,128,128)
    """

    def __init__(self, in_channels=3, bayar_channels=32, out_channels=128, target_size=64):
        super().__init__()
        self.bayar = BayarConv2d(in_channels=in_channels, out_channels=bayar_channels)
        n_strides = _strides_for_target(target_size, input_size=256)
        self.downsample = _build_strided_downsample(bayar_channels, out_channels, n_strides)
        self.target_size = target_size

    def forward(self, x):
        """
        Args:
            x: (B, 3, 256, 256) input images
        Returns:
            (B, out_channels, target_size, target_size) noise features
        """
        # BayarConv: 中心权重 = -sum(其他权重), 强制提取高频预测残差, 抑制语义内容
        noise = self.bayar(x)
        # noise: (B, 32, 256, 256) -- 32个高通滤波器的响应
        return self.downsample(noise)


class NPRExtractor(nn.Module):
    """
    NPR residual extractor followed by stride-2 conv blocks.

    For target_size=64: 2 stride-2 blocks, output (B, out_channels, 64, 64)
    For target_size=128: 1 stride-2 block, output (B, out_channels, 128, 128)
    """

    def __init__(self, out_channels=128, target_size=64):
        super().__init__()
        n_strides = _strides_for_target(target_size, input_size=256)
        self.downsample = _build_strided_downsample(3, out_channels, n_strides)
        self.target_size = target_size

    def _nearest_down_up(self, x, factor=0.5):
        down = F.interpolate(x, scale_factor=factor, mode='nearest', recompute_scale_factor=True)
        return F.interpolate(down, size=x.shape[-2:], mode='nearest')

    def forward(self, x):
        npr = x - self._nearest_down_up(x, 0.5)
        return self.downsample(npr * 2.0 / 3.0)


class HybridArtifactExtractor(nn.Module):
    """
    Gated fusion of BayarConv residual features and NPR residual features.

    Both branches output (B, out_channels, target_size, target_size).
    A spatial-channel gate chooses between learnable prediction residuals
    (Bayar) and fixed GAN upsampling residuals (NPR).
    """

    def __init__(self, out_channels=128, target_size=64):
        super().__init__()
        self.bayar_extractor = NoiseExtractor(out_channels=out_channels, target_size=target_size)
        self.npr_extractor = NPRExtractor(out_channels=out_channels, target_size=target_size)
        self.gate = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.target_size = target_size

    def forward(self, x):
        bayar_feat = self.bayar_extractor(x)
        npr_feat = self.npr_extractor(x)
        gate = self.gate(torch.cat([bayar_feat, npr_feat], dim=1))
        return gate * npr_feat + (1.0 - gate) * bayar_feat


class FeatureFusion(nn.Module):
    """
    Concatenate noise features and shallow backbone features, project with 1x1 conv.

    Default for Swin path:
      noise (B, 128, 64, 64) + shallow (B, 96, 64, 64) -> F_fuse (B, 256, 64, 64)

    For Xception path (β scheme):
      noise (B, 128, 128, 128) + shallow (B, 64, 128, 128) -> F_fuse (B, 256, 128, 128)

    The two inputs MUST already share spatial size. Caller is responsible for
    matching artifact_extractor target_size to backbone shallow output size.
    """

    def __init__(self, in_channels=224, out_channels=256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, noise_feat, shallow_feat):
        """
        Concatenate residual + shallow on channel dim, project to hidden_dim.

        Args:
            noise_feat: (B, C_noise, H, W) -- artifact extractor output
            shallow_feat: (B, C_shallow, H, W) -- backbone shallow feature
        Returns:
            (B, out_channels, H, W) -- F_fuse
        """
        if noise_feat.shape[-2:] != shallow_feat.shape[-2:]:
            raise ValueError(
                f"FeatureFusion requires matching spatial size, got "
                f"noise={tuple(noise_feat.shape)} vs shallow={tuple(shallow_feat.shape)}")
        fused = torch.cat([noise_feat, shallow_feat], dim=1)
        return self.proj(fused)


class MaskPooling(nn.Module):
    """
    Masked average pooling: pool spatial features per semantic region.

    For each of 5 nodes, apply the binary mask and compute the spatial average.

    Input: F_fuse (B, D, 64, 64), masks (B, 5, 64, 64)
    Output: Z (B, 5, D)
    """

    def __init__(self, num_nodes=5):
        super().__init__()
        self.num_nodes = num_nodes

    def forward(self, features, masks):
        """
        掩码加权池化: 用每个部位的二值掩码对空间特征做区域平均, 将不规则区域
        结构化为固定数量的图节点.

        Args:
            features: (B, D=256, H=64, W=64) -- 融合后的空间特征 F_fuse
            masks: (B, 5, 64, 64) -- 5个人脸部位的二值掩码 (由SegFace生成)
                每个掩码对应一个操纵部位, 值为0或1
        Returns:
            (B, 5, 256) -- 5个图节点特征, 即技术方案中的 Z
        """
        B, D, H, W = features.shape
        # B=batch, D=256(特征维度), H=W=64(空间尺寸)

        # 确保掩码与特征的空间尺寸一致
        if masks.shape[-2:] != (H, W):
            masks = F.interpolate(masks, size=(H, W), mode='nearest')

        feat_flat = features.flatten(2)
        # feat_flat: (B, 256, 4096) -- 将64x64展平为4096个空间位置

        mask_flat = masks.flatten(2)
        # mask_flat: (B, 5, 4096) -- 每个部位掩码也展平

        # 计算每个掩码的有效像素数 (用于归一化)
        mask_sum = mask_flat.sum(dim=2, keepdim=True).clamp(min=1e-6)
        # mask_sum: (B, 5, 1) -- 每个部位的掩码面积, clamp防止除零

        feat_flat_t = feat_flat.permute(0, 2, 1)
        # feat_flat_t: (B, 4096, 256) -- 转置以便矩阵乘法

        # 掩码加权求和: mask(B,5,4096) × feat(B,4096,256) = (B,5,256)
        node_features = torch.bmm(mask_flat, feat_flat_t)
        # node_features: (B, 5, 256) -- 每个部位区域的特征加权总和

        node_features = node_features / mask_sum
        # node_features: (B, 5, 256) -- 除以掩码面积, 得到掩码加权平均
        # 这就是技术方案公式: z_i = sum(M_i(p) * F_fuse(p)) / sum(M_i(p))

        return node_features


# =============================================================================
# 新增: 层级异常感知图构建器
# =============================================================================

class GraphRelationLayer(nn.Module):
    """Transformer encoder 层, 用于图 token 间的关系建模.

    Pre-norm 结构: LN -> Self-Attention -> Residual -> LN -> FFN -> Residual
    """

    def __init__(self, d_model, nhead, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src):
        """
        Args:
            src: (S, B, D) -- seq-first 格式的 token 序列
        Returns:
            (S, B, D) -- 关系增强后的 token 序列
        """
        src2 = self.norm1(src)
        src2 = self.self_attn(src2, src2, src2)[0]
        src = src + self.dropout1(src2)

        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(F.relu(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src


class AttentionPooling(nn.Module):
    """注意力加权池化: 将 n 个 token 聚合为 1 个 token.

    使用小 MLP 计算每个 token 的重要性权重, softmax 归一化后加权求和.
    相比直接平均, 能让模型自适应关注最有价值的局部异常 token.
    """

    def __init__(self, feat_dim=256):
        super().__init__()
        self.attn_mlp = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 4),
            nn.Tanh(),
            nn.Linear(feat_dim // 4, 1),
        )

    def forward(self, tokens):
        """
        Args:
            tokens: (B, n, D)
        Returns:
            (B, D) -- 注意力加权聚合后的单个 token
        """
        weights = self.attn_mlp(tokens)    # (B, n, 1) -- 每个 token 的原始权重
        weights = F.softmax(weights, dim=1)  # (B, n, 1) -- softmax 归一化
        return (tokens * weights).sum(dim=1)   # (B, D) -- 加权求和


class HierarchicalGraphBuilder(nn.Module):
    """两级层级异常感知图构建器.

    第一层 (部位内异常建模):
      对每个部位:
        1. 从异常分数图中选 top-n 个异常中心点
        2. 每个中心点: 取中心 + 8邻域 top-k 邻居, 加权池化 → 1个局部 token
        3. n 个局部 token 经注意力池化 → 1个部位 token
      结果: Z_part (B, 5, D)

    第二层 (全局关系建模):
      1. 从非部位区域(上下文)选 top-m 个异常中心 → m 个上下文 token
      2. 拼接 5 个部位 token + m 个上下文 token, 加上 token 类型嵌入
      3. 经 Transformer encoder 关系建模
      结果: F_graph (B, 5+m, D)

    Args:
        feat_dim: 特征维度 (默认 256)
        n_per_part: 每个部位选择的异常中心数 (默认 3)
        m_context: 上下文异常 token 数 (默认 4)
        k_neighbors: 每个中心从 8 邻域中选择的 top-k 邻居数 (默认 5)
        num_parts: 部位数量 (默认 5)
        enc_layers: 关系编码器层数 (默认 2)
        enc_heads: 关系编码器注意力头数 (默认 8)
        dropout: dropout 比率
    """

    def __init__(self, feat_dim=256, n_per_part=3, m_context=4, k_neighbors=5,
                 num_parts=5, enc_layers=2, enc_heads=8, dropout=0.1,
                 use_multiscale=False):
        super().__init__()
        self.feat_dim = feat_dim
        self.n_per_part = n_per_part
        self.m_context = m_context
        self.k_neighbors = min(k_neighbors, 8)  # 8邻域最多8个邻居
        self.num_parts = num_parts

        # ---- 异常分数图: 1x1 conv + sigmoid ----
        self.score_conv = nn.Conv2d(feat_dim, 1, kernel_size=1)

        # ---- 注意力池化: n 个局部 token → 1 个部位 token (所有部位共享权重) ----
        self.part_attn_pool = AttentionPooling(feat_dim)

        # ---- Token 类型嵌入: part=0, context=1 ----
        self.token_type_embed = nn.Embedding(2, feat_dim)

        # ---- 图节点位置编码: 每个 token 一个可学习位置嵌入 ----
        # 前 num_parts 个对应 5 个部位 (固定语义顺序),
        # 后 m_context 个对应上下文 token
        self.graph_pos_embed = nn.Embedding(num_parts + m_context, feat_dim)

        # ---- 第二层关系编码器: 轻量 Transformer encoder ----
        self.enc_layers = nn.ModuleList([
            GraphRelationLayer(feat_dim, enc_heads, feat_dim * 4, dropout)
            for _ in range(enc_layers)
        ])
        self.norm = nn.LayerNorm(feat_dim)

        # ---- 多尺度图 token 增强 ----
        self.use_multiscale = use_multiscale
        if use_multiscale:
            # noise_token(256) + S2(256) + S3(256) + S4(256) = 1024 → 256
            self.ms_part_fusion = nn.Sequential(
                nn.Linear(feat_dim * 4, feat_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(feat_dim * 2, feat_dim),
            )

        # ---- 8邻域偏移量 (dy, dx), 注册为 buffer 随模型自动迁移设备 ----
        self.register_buffer('neighbor_offsets',
            torch.tensor([[-1, -1], [-1, 0], [-1, 1],
                          [0, -1],           [0, 1],
                          [1, -1],  [1, 0],  [1, 1]], dtype=torch.long))

    # -----------------------------------------------------------------
    # 内部方法
    # -----------------------------------------------------------------

    def _extract_center_features(self, feat_2d, centers, src_H, src_W):
        """将 src_H x src_W 空间中的中心点坐标映射到 feat_2d 的分辨率, 提取特征.

        Args:
            feat_2d: (B, D, H_f, W_f) -- 目标尺度的 2D 特征图
            centers: (B, n) -- 在 src_H x src_W 空间中的展平索引
            src_H, src_W: 中心点所在的原始空间尺寸 (64, 64)
        Returns:
            (B, n, D) -- 提取的特征
        """
        B, D, H_f, W_f = feat_2d.shape
        n = centers.shape[1]

        cy = centers // src_W   # (B, n)
        cx = centers % src_W    # (B, n)

        scale_y = H_f / src_H
        scale_x = W_f / src_W
        ty = (cy.float() * scale_y).long().clamp(0, H_f - 1)  # (B, n)
        tx = (cx.float() * scale_x).long().clamp(0, W_f - 1)  # (B, n)

        feat_flat = feat_2d.reshape(B, D, H_f * W_f)   # (B, D, H_f*W_f)
        target_indices = ty * W_f + tx                  # (B, n)

        idx_expanded = target_indices.unsqueeze(1).expand(-1, D, -1)  # (B, D, n)
        extracted = torch.gather(feat_flat, 2, idx_expanded)          # (B, D, n)

        return extracted.permute(0, 2, 1)  # (B, n, D)

    def _compute_score_map(self, F_fuse):
        """生成异常分数图.

        Args:
            F_fuse: (B, D, H, W)
        Returns:
            score_map: (B, 1, H, W) -- 每个像素的异常概率, 值域 [0, 1]
        """
        return torch.sigmoid(self.score_conv(F_fuse))

    def _select_topn(self, score_map, mask, n):
        """在掩码区域内选出异常分数最高的 n 个位置.

        Args:
            score_map: (B, 1, H, W) -- 异常分数图
            mask: (B, H, W) 或 (B, 1, H, W) -- 搜索区域的二值掩码
            n: 选择的中心点数量
        Returns:
            indices: (B, n) -- 展平后的位置索引 (范围 [0, H*W-1])
        """
        B = score_map.shape[0]
        if mask.dim() == 4:
            mask = mask.squeeze(1)
        # mask: (B, H, W)

        scores = score_map.squeeze(1) * mask  # (B, H, W) -- 非掩码区域置0
        scores_flat = scores.reshape(B, -1)   # (B, H*W)

        # 非掩码区域设为 -1, 确保不被选中
        mask_flat = mask.reshape(B, -1)
        scores_flat = scores_flat.masked_fill(mask_flat < 0.5, -1.0)

        _, indices = scores_flat.topk(n, dim=1)  # (B, n)
        return indices

    def _extract_local_tokens(self, F_fuse, score_map, center_indices, H, W):
        """从异常中心点提取局部 token.

        对每个中心点:
          1. 获取 8 邻域坐标 (边界处 clamp)
          2. 按异常分数选 top-k 个邻居
          3. 用 "中心 + top-k 邻居" 的分数做 softmax 加权池化, 生成 1 个局部 token

        Args:
            F_fuse: (B, D, H, W) -- 融合特征图
            score_map: (B, 1, H, W) -- 异常分数图
            center_indices: (B, n) -- 中心点的展平索引
            H, W: 空间尺寸
        Returns:
            local_tokens: (B, n, D) -- n 个局部 token
        """
        B, D = F_fuse.shape[0], F_fuse.shape[1]
        n = center_indices.shape[1]
        k = self.k_neighbors

        F_flat = F_fuse.reshape(B, D, H * W)       # (B, D, H*W)
        score_flat = score_map.reshape(B, -1)       # (B, H*W)

        # ---- 1. 计算所有中心的 8 邻域坐标 ----
        cy = center_indices // W   # (B, n) -- y 坐标
        cx = center_indices % W    # (B, n) -- x 坐标

        offsets = self.neighbor_offsets  # (8, 2)
        # 广播: (B, n, 1) + (1, 1, 8) → (B, n, 8)
        ny = cy.unsqueeze(2) + offsets[:, 0].reshape(1, 1, 8)
        nx = cx.unsqueeze(2) + offsets[:, 1].reshape(1, 1, 8)

        ny = ny.clamp(0, H - 1)  # (B, n, 8)
        nx = nx.clamp(0, W - 1)  # (B, n, 8)

        neighbor_flat = ny * W + nx  # (B, n, 8) -- 邻居展平索引

        # ---- 2. 获取邻居分数, 选 top-k ----
        # score_flat (B, H*W) → expand (B, n, H*W) → gather → (B, n, 8)
        score_expanded = score_flat.unsqueeze(1).expand(-1, n, -1)
        neighbor_scores = torch.gather(score_expanded, 2, neighbor_flat)  # (B, n, 8)

        topk_scores, topk_local_idx = neighbor_scores.topk(k, dim=2)   # (B, n, k)
        topk_flat = torch.gather(neighbor_flat, 2, topk_local_idx)     # (B, n, k)

        # ---- 3. 合并: 中心 + top-k 邻居 ----
        center_flat = center_indices.unsqueeze(2)                       # (B, n, 1)
        all_indices = torch.cat([center_flat, topk_flat], dim=2)        # (B, n, 1+k)

        center_scores = torch.gather(score_expanded, 2, center_flat)   # (B, n, 1)
        all_scores = torch.cat([center_scores, topk_scores], dim=2)    # (B, n, 1+k)
        all_weights = F.softmax(all_scores, dim=2)                     # (B, n, 1+k)

        # ---- 4. 取特征并加权池化 ----
        # 将 (B, n, 1+k) 的索引展平为 (B, n*(1+k)), 在 F_flat 上 gather
        idx_flat = all_indices.reshape(B, n * (1 + k))                 # (B, n*(1+k))
        idx_expanded = idx_flat.unsqueeze(1).expand(-1, D, -1)         # (B, D, n*(1+k))
        all_feats = torch.gather(F_flat, 2, idx_expanded)              # (B, D, n*(1+k))
        all_feats = all_feats.reshape(B, D, n, 1 + k)                 # (B, D, n, 1+k)
        all_feats = all_feats.permute(0, 2, 3, 1)                     # (B, n, 1+k, D)

        # softmax 加权求和
        weighted = all_feats * all_weights.unsqueeze(3)                # (B, n, 1+k, D)
        local_tokens = weighted.sum(dim=2)                             # (B, n, D)

        return local_tokens

    # -----------------------------------------------------------------
    # forward
    # -----------------------------------------------------------------

    def forward(self, F_fuse, node_masks,
                mem_s2_2d=None, mem_s3_2d=None, mem_s4_2d=None):
        """
        两级层级图构建.

        Args:
            F_fuse: (B, 256, 64, 64) -- 融合特征图 (BayarConv噪声 + Swin浅层)
            node_masks: (B, 5, 64, 64) -- 5个人脸部位的二值掩码
            mem_s2_2d: (B, 256, 16, 16) -- Swin Stage 2 投影后的 2D 特征 (可选)
            mem_s3_2d: (B, 256, 16, 16) -- Swin Stage 3 投影后的 2D 特征 (可选)
            mem_s4_2d: (B, 256, 8, 8)   -- Swin Stage 4 投影后的 2D 特征 (可选)
        Returns:
            F_part: (B, 5, 256) -- 5个部位 token (从 F_graph 中拆分)
            F_ctx: (B, m, 256) -- m个上下文 token (从 F_graph 中拆分)
            F_graph: (B, 5+m, 256) -- 关系增强后的全部 token
            graph_pos: (5+m, 1, 256) -- 图节点位置编码 (用于解码器交叉注意力 key 端)
        """
        B, D, H, W = F_fuse.shape

        # ===== 1. 异常分数图 =====
        score_map = self._compute_score_map(F_fuse)
        # score_map: (B, 1, 64, 64) -- 每个像素的异常概率

        # ===== 2. 第一层: 部位内异常建模 =====
        part_tokens = []
        all_part_centers = []
        for p in range(self.num_parts):
            part_mask = node_masks[:, p]  # (B, 64, 64)

            # 2a. 在该部位掩码内选 top-n 异常中心
            centers = self._select_topn(score_map, part_mask, self.n_per_part)
            # centers: (B, n)
            all_part_centers.append(centers)

            # 2b. 每个中心提取局部 token (中心 + top-k 邻居加权池化)
            local_tokens = self._extract_local_tokens(F_fuse, score_map, centers, H, W)
            # local_tokens: (B, n, D) -- n 个局部异常 token

            # 2c. 注意力池化: n 个局部 token → 1 个部位 token
            part_token = self.part_attn_pool(local_tokens)
            # part_token: (B, D)
            part_tokens.append(part_token)

        Z_part = torch.stack(part_tokens, dim=1)
        # Z_part: (B, 5, D) -- 5 个部位 token (噪声+浅层特征)

        # ===== 2.5 多尺度图 token 增强 =====
        if self.use_multiscale and mem_s2_2d is not None:
            # 将每个部位的 n 个中心点坐标拼成 (B, 5*n), 批量处理
            stacked_centers = torch.stack(all_part_centers, dim=1)  # (B, 5, n)
            flat_centers = stacked_centers.reshape(B, -1)           # (B, 5*n)

            ms_scale_parts = []
            for scale_feat in [mem_s2_2d, mem_s3_2d, mem_s4_2d]:
                # 在该尺度特征图上, 按映射后的中心坐标提取特征
                feats = self._extract_center_features(
                    scale_feat, flat_centers, H, W)                 # (B, 5*n, D)
                feats = feats.reshape(B, self.num_parts,
                                     self.n_per_part, D)            # (B, 5, n, D)
                scale_parts = feats.mean(dim=2)                     # (B, 5, D)
                ms_scale_parts.append(scale_parts)

            # 拼接: 噪声 token + S2 + S3 + S4 → MLP 融合
            ms_input = torch.cat(
                [Z_part] + ms_scale_parts, dim=-1)                  # (B, 5, 4*D)
            Z_part = self.ms_part_fusion(ms_input)                  # (B, 5, D)

        # ===== 3. 上下文 token 提取 =====
        # 上下文区域 = 5个部位并集之外的区域
        union_mask = node_masks.sum(dim=1, keepdim=True).clamp(0, 1)   # (B, 1, 64, 64)
        ctx_mask = 1.0 - union_mask                                    # (B, 1, 64, 64)

        # 在上下文区域选 top-m 异常中心
        ctx_centers = self._select_topn(score_map, ctx_mask, self.m_context)
        # ctx_centers: (B, m)

        # 与部位 token 相同方式提取局部 token (无需二次池化, 每个中心直接出1个token)
        Z_ctx = self._extract_local_tokens(F_fuse, score_map, ctx_centers, H, W)
        # Z_ctx: (B, m, D) -- m 个上下文 token

        # ===== 4. Token 类型嵌入 =====
        part_type = torch.zeros(B, self.num_parts, dtype=torch.long, device=F_fuse.device)
        ctx_type = torch.ones(B, self.m_context, dtype=torch.long, device=F_fuse.device)

        Z_part = Z_part + self.token_type_embed(part_type)  # (B, 5, D) + type=0
        Z_ctx = Z_ctx + self.token_type_embed(ctx_type)     # (B, m, D) + type=1

        # ===== 5. 第二层: 全局关系建模 =====
        Z_global = torch.cat([Z_part, Z_ctx], dim=1)
        # Z_global: (B, 5+m, D) -- 所有 token 拼接

        # Transformer encoder (seq-first 格式)
        x = Z_global.permute(1, 0, 2)  # (5+m, B, D)
        for layer in self.enc_layers:
            x = layer(x)
        x = self.norm(x)
        F_graph = x.permute(1, 0, 2)   # (B, 5+m, D)

        # 拆分输出
        F_part = F_graph[:, :self.num_parts]    # (B, 5, D) -- 关系增强后的部位 token
        F_ctx = F_graph[:, self.num_parts:]     # (B, m, D) -- 关系增强后的上下文 token

        # 图节点位置编码: 用于解码器交叉注意力的 key 端
        total = self.num_parts + self.m_context
        pos_ids = torch.arange(total, device=F_fuse.device)
        graph_pos = self.graph_pos_embed(pos_ids)   # (5+m, D)
        graph_pos = graph_pos.unsqueeze(1)           # (5+m, 1, D) -- 广播到 batch

        return F_part, F_ctx, F_graph, graph_pos
