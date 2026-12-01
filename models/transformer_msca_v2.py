"""
Multi-Scale Cross-Attention (MSCA) Decoder V2.

基于 transformer_msca.py，关键改进：
  - 将 Gaussian 空间先验从仅 S4 扩展到 S2/S3 所有尺度
  - S4 (8x8): GaussianMultiheadAttention，参考点由 MLP 预测（不变）
  - S3 (16x16): GaussianMultiheadAttention，独立参考点 + 偏移 + 缩放
  - S2 (16x16 pooled): GaussianMultiheadAttention，独立参考点 + 偏移 + 缩放
  - 其余结构不变：分层门控融合、图分支交叉注意力、FFN

设计理由 (DAB-DETR, ICLR 2022):
  deepfake 操纵是空间局部的，S2/S3 同样需要空间聚焦。
  原版仅 S4 有高斯偏置，S2/S3 的 256 个 KV 位置中大量是无关背景。
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .attention_layer import GaussianMultiheadAttention


class GatedFusion(nn.Module):
    """Gated fusion of two feature streams.

    gate = sigmoid(W_a @ a + W_b @ b + bias)
    output = gate * a + (1 - gate) * b
    """

    def __init__(self, d_model):
        super().__init__()
        self.w_a = nn.Linear(d_model, d_model)
        self.w_b = nn.Linear(d_model, d_model)

    def forward(self, a, b):
        gate = torch.sigmoid(self.w_a(a) + self.w_b(b))
        return gate * a + (1 - gate) * b


class MSCAv2DecoderLayer(nn.Module):
    """MSCA V2 decoder layer — Gaussian spatial prior on ALL scales.

    处理流程 (与 V1 相同的 8 步，但 Step 3/4 改用 GaussianMHA):
      1. 因果自注意力
      2. Stage 4 交叉注意力 (8x8, 高斯偏置) — 不变
      3. Stage 3 交叉注意力 (16x16, 高斯偏置) — V2 新增
      4. Stage 2 交叉注意力 (16x16, 高斯偏置) — V2 新增
      5. 分层门控融合: S2+S3 -> 与 S4 融合 -> 视觉证据
      6. Graph 交叉注意力 (独立)
      7. 门控合并: 视觉 + 图 -> 最终输出
      8. FFN
    """

    def __init__(self, d_model=256, nhead=4, dim_feedforward=512, dropout=0.1,
                 s4_size=8, s3_size=16, s2_size=16, smooth=4.0, layer_index=0):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.smooth = smooth
        self.layer_index = layer_index

        # --- 1. Self-attention ---
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm_sa = nn.LayerNorm(d_model)
        self.dropout_sa = nn.Dropout(dropout)

        # --- 2. Stage 4 cross-attention (Gaussian-biased, 8x8) --- 不变
        self.cross_attn_s4 = GaussianMultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm_s4 = nn.LayerNorm(d_model)
        self.dropout_s4 = nn.Dropout(dropout)

        # S4 Gaussian 参考点
        if layer_index == 0:
            self.point_ref_s4 = nn.Sequential(
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, 2),
            )
        self.point_offset_s4 = nn.Linear(d_model, 2 * nhead)
        self.point_scale_s4 = nn.Linear(d_model, 2 * nhead)
        self.norm_point_s4 = nn.LayerNorm(d_model)

        self.s4_size = s4_size
        grid_y, grid_x = torch.meshgrid(
            torch.arange(0, s4_size, dtype=torch.float),
            torch.arange(0, s4_size, dtype=torch.float),
            indexing='ij')
        grid = torch.stack((grid_x, grid_y), dim=2).reshape(-1, 2)
        self.register_buffer('grid_s4', grid)

        nn.init.zeros_(self.point_scale_s4.weight)
        with torch.no_grad():
            nn.init.ones_(self.point_scale_s4.bias)

        # --- 3. Stage 3 cross-attention (Gaussian-biased, 16x16) --- V2 改进
        self.cross_attn_s3 = GaussianMultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm_s3 = nn.LayerNorm(d_model)
        self.dropout_s3 = nn.Dropout(dropout)

        # S3 Gaussian 参考点
        if layer_index == 0:
            self.point_ref_s3 = nn.Sequential(
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, 2),
            )
        self.point_offset_s3 = nn.Linear(d_model, 2 * nhead)
        self.point_scale_s3 = nn.Linear(d_model, 2 * nhead)
        self.norm_point_s3 = nn.LayerNorm(d_model)

        self.s3_size = s3_size
        grid_y3, grid_x3 = torch.meshgrid(
            torch.arange(0, s3_size, dtype=torch.float),
            torch.arange(0, s3_size, dtype=torch.float),
            indexing='ij')
        grid3 = torch.stack((grid_x3, grid_y3), dim=2).reshape(-1, 2)
        self.register_buffer('grid_s3', grid3)

        nn.init.zeros_(self.point_scale_s3.weight)
        with torch.no_grad():
            nn.init.ones_(self.point_scale_s3.bias)

        # --- 4. Stage 2 cross-attention (Gaussian-biased, 16x16 pooled) --- V2 改进
        self.cross_attn_s2 = GaussianMultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm_s2 = nn.LayerNorm(d_model)
        self.dropout_s2 = nn.Dropout(dropout)

        # S2 Gaussian 参考点
        if layer_index == 0:
            self.point_ref_s2 = nn.Sequential(
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, 2),
            )
        self.point_offset_s2 = nn.Linear(d_model, 2 * nhead)
        self.point_scale_s2 = nn.Linear(d_model, 2 * nhead)
        self.norm_point_s2 = nn.LayerNorm(d_model)

        self.s2_size = s2_size
        grid_y2, grid_x2 = torch.meshgrid(
            torch.arange(0, s2_size, dtype=torch.float),
            torch.arange(0, s2_size, dtype=torch.float),
            indexing='ij')
        grid2 = torch.stack((grid_x2, grid_y2), dim=2).reshape(-1, 2)
        self.register_buffer('grid_s2', grid2)

        nn.init.zeros_(self.point_scale_s2.weight)
        with torch.no_grad():
            nn.init.ones_(self.point_scale_s2.bias)

        # --- 5. Hierarchical gated fusion ---
        self.gate_local_mid = GatedFusion(d_model)
        self.gate_visual = GatedFusion(d_model)

        # --- 6. Graph cross-attention ---
        self.cross_attn_graph = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm_graph = nn.LayerNorm(d_model)
        self.dropout_graph = nn.Dropout(dropout)

        # --- 7. Gated combine: visual + graph ---
        self.gate_final = GatedFusion(d_model)

        # --- 8. FFN ---
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout_ffn = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.dropout_out = nn.Dropout(dropout)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def _compute_gaussian(self, tgt, query_pos, bs, point_ref_previous,
                          scale_name, grid, spatial_size):
        """计算指定尺度的高斯注意力偏置.

        Args:
            tgt: (L, B, D)
            query_pos: (L, B, D)
            bs: batch size
            point_ref_previous: (L, B, 2*nheads) or None
            scale_name: 'S4', 'S3', or 'S2'
            grid: (HW, 2) -- 该尺度的空间网格坐标
            spatial_size: int -- 该尺度的空间边长
        Returns:
            gaussian: (L, HW, B*nheads)
            point_ref: (L, B, 2*nheads)
        """
        tgt_len = tgt.shape[0]

        # 选择对应尺度的模块
        if scale_name == 'S4':
            norm_point = self.norm_point_s4
            point_offset = self.point_offset_s4
            point_scale = self.point_scale_s4
            point_ref_mlp = getattr(self, 'point_ref_s4', None)
        elif scale_name == 'S3':
            norm_point = self.norm_point_s3
            point_offset = self.point_offset_s3
            point_scale = self.point_scale_s3
            point_ref_mlp = getattr(self, 'point_ref_s3', None)
        else:  # S2
            norm_point = self.norm_point_s2
            point_offset = self.point_offset_s2
            point_scale = self.point_scale_s2
            point_ref_mlp = getattr(self, 'point_ref_s2', None)

        out = norm_point(tgt + query_pos) if query_pos is not None else norm_point(tgt)

        if self.layer_index == 0 and point_ref_mlp is not None:
            point_ref = point_ref_mlp(out).sigmoid() * (spatial_size - 1)
            point_ref = point_ref.repeat(1, 1, self.nhead)
        else:
            point_ref = point_ref_previous

        offset = point_offset(out)
        point = (point_ref + offset).view(tgt_len, -1, 2)

        scale = point_scale(out)
        scale = (scale * scale).view(tgt_len, -1, 2).unsqueeze(1)

        grid_expanded = grid.unsqueeze(0).unsqueeze(2)
        distance = ((point.unsqueeze(1) - grid_expanded).pow(2) * scale).sum(-1)
        gaussian = -distance.abs() / self.smooth

        if self.layer_index == 0:
            return gaussian, point_ref
        return gaussian, point_ref_previous

    def forward(self, tgt, mem_s4, mem_s3, mem_s2, graph_memory,
                tgt_mask=None,
                tgt_key_padding_mask=None,
                pos_s4=None, pos_s3=None, pos_s2=None,
                query_pos=None,
                graph_pos=None,
                point_ref_s4_prev=None,
                point_ref_s3_prev=None,
                point_ref_s2_prev=None):
        """
        Args:
            tgt: (6, B, 256)
            mem_s4: (64, B, 256)   -- Stage 4 memory (8x8)
            mem_s3: (256, B, 256)  -- Stage 3 memory (16x16)
            mem_s2: (256, B, 256)  -- Stage 2 memory (16x16 pooled)
            graph_memory: (5+m, B, 256)
            point_ref_s4_prev: S4 Gaussian 参考点 (跨层传递)
            point_ref_s3_prev: S3 Gaussian 参考点 (跨层传递)
            point_ref_s2_prev: S2 Gaussian 参考点 (跨层传递)
        Returns:
            output: (6, B, 256)
            point_ref_s4, point_ref_s3, point_ref_s2
        """
        bs = tgt.shape[1]

        # ===== 1. Causal self-attention =====
        tgt2 = self.norm_sa(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2,
                              attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout_sa(tgt2)

        # ===== 2. Stage 4 cross-attn (Gaussian-biased, 8x8) =====
        gaussian_s4, point_ref_s4 = self._compute_gaussian(
            tgt, query_pos, bs, point_ref_s4_prev,
            'S4', self.grid_s4, self.s4_size)

        tgt_n = self.norm_s4(tgt)
        out_s4 = self.cross_attn_s4(
            query=self.with_pos_embed(tgt_n, query_pos),
            key=self.with_pos_embed(mem_s4, pos_s4),
            value=mem_s4,
            gaussian=[gaussian_s4])[0]
        a_s4 = tgt + self.dropout_s4(out_s4)

        # ===== 3. Stage 3 cross-attn (Gaussian-biased, 16x16) =====
        gaussian_s3, point_ref_s3 = self._compute_gaussian(
            tgt, query_pos, bs, point_ref_s3_prev,
            'S3', self.grid_s3, self.s3_size)

        tgt_n = self.norm_s3(tgt)
        out_s3 = self.cross_attn_s3(
            query=self.with_pos_embed(tgt_n, query_pos),
            key=self.with_pos_embed(mem_s3, pos_s3),
            value=mem_s3,
            gaussian=[gaussian_s3])[0]
        a_s3 = tgt + self.dropout_s3(out_s3)

        # ===== 4. Stage 2 cross-attn (Gaussian-biased, 16x16 pooled) =====
        gaussian_s2, point_ref_s2 = self._compute_gaussian(
            tgt, query_pos, bs, point_ref_s2_prev,
            'S2', self.grid_s2, self.s2_size)

        tgt_n = self.norm_s2(tgt)
        out_s2 = self.cross_attn_s2(
            query=self.with_pos_embed(tgt_n, query_pos),
            key=self.with_pos_embed(mem_s2, pos_s2),
            value=mem_s2,
            gaussian=[gaussian_s2])[0]
        a_s2 = tgt + self.dropout_s2(out_s2)

        # ===== 5. Hierarchical gated fusion =====
        a_local_mid = self.gate_local_mid(a_s2, a_s3)
        a_visual = self.gate_visual(a_local_mid, a_s4)

        # ===== 6. Graph cross-attention (independent) =====
        tgt_n = self.norm_graph(tgt)
        out_graph = self.cross_attn_graph(
            query=self.with_pos_embed(tgt_n, query_pos),
            key=self.with_pos_embed(graph_memory, graph_pos),
            value=graph_memory)[0]
        a_graph = tgt + self.dropout_graph(out_graph)

        # ===== 7. Gated combine: visual + graph =====
        tgt = self.gate_final(a_visual, a_graph)

        # ===== 8. FFN (pre-norm) =====
        tgt2 = self.norm_ffn(tgt)
        tgt2 = self.linear2(self.dropout_ffn(F.relu(self.linear1(tgt2))))
        tgt = tgt + self.dropout_out(tgt2)

        return tgt, point_ref_s4, point_ref_s3, point_ref_s2


class MSCAv2Decoder(nn.Module):
    """Multi-Scale Cross-Attention Decoder V2.

    与 V1 相同的接口，但内部各尺度都使用 Gaussian 空间先验。
    每个尺度维护独立的参考点，跨层传递。
    """

    def __init__(self, num_layers, d_model=256, nhead=4,
                 dim_feedforward=512, dropout=0.1,
                 s4_size=8, s3_size=16, s2_size=16, smooth=4.0):
        super().__init__()
        self.layers = nn.ModuleList([
            MSCAv2DecoderLayer(
                d_model=d_model, nhead=nhead,
                dim_feedforward=dim_feedforward, dropout=dropout,
                s4_size=s4_size, s3_size=s3_size, s2_size=s2_size,
                smooth=smooth,
                layer_index=i)
            for i in range(num_layers)
        ])
        self.num_layers = num_layers
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tgt, mem_s4, mem_s3, mem_s2, graph_memory,
                tgt_mask=None,
                tgt_key_padding_mask=None,
                pos_s4=None, pos_s3=None, pos_s2=None,
                query_pos=None,
                graph_pos=None):
        """接口与 MSCADecoder 完全一致，可直接替换。"""
        output = tgt
        point_ref_s4 = None
        point_ref_s3 = None
        point_ref_s2 = None

        for layer in self.layers:
            output, point_ref_s4, point_ref_s3, point_ref_s2 = layer(
                output, mem_s4, mem_s3, mem_s2, graph_memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                pos_s4=pos_s4, pos_s3=pos_s3, pos_s2=pos_s2,
                query_pos=query_pos,
                graph_pos=graph_pos,
                point_ref_s4_prev=point_ref_s4,
                point_ref_s3_prev=point_ref_s3,
                point_ref_s2_prev=point_ref_s2)

        output = self.norm(output)
        return output


def build_msca_v2_decoder(config):
    """Build MSCA V2 decoder from config."""
    return MSCAv2Decoder(
        num_layers=config.dec_layers,
        d_model=config.hidden_dim,
        nhead=config.nheads,
        dim_feedforward=config.dim_feedforward,
        dropout=config.dropout,
        s4_size=config.imgsize // 32,  # 256 -> 8
        s3_size=config.imgsize // 16,  # 256 -> 16
        s2_size=config.imgsize // 16,  # pooled to 16x16
        smooth=config.smooth,
    )
