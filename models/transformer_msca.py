"""
Multi-Scale Cross-Attention (MSCA) Decoder.

Replaces G-MSCA. Uses Stage 2/3/4 as three independent spatial memory sources,
plus F_graph as independent graph memory. No FiLM modulation.

Each decoder layer:
  1. Causal self-attention
  2. Cross-attention with Stage 4 (8x8, global) + Gaussian bias
  3. Cross-attention with Stage 3 (16x16, mid-scale)
  4. Cross-attention with Stage 2 (32x32 -> pooled 16x16, local/boundary)
  5. Gated hierarchical fusion: (S2+S3) -> merge with S4 -> visual evidence
  6. Cross-attention with graph memory (F_graph, independent)
  7. Gated combine: visual + graph -> final
  8. FFN

Key design:
  - Separate cross-attn per scale (not concat)
  - Hierarchical gated fusion (not equal-weight sum)
  - Graph memory as independent branch (no FiLM compression)
  - Gaussian bias preserved for Stage 4 spatial attention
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
        """
        Args:
            a, b: (L, B, D) -- 两路特征
        Returns:
            (L, B, D) -- 门控融合结果
        """
        gate = torch.sigmoid(self.w_a(a) + self.w_b(b))
        # gate: (L, B, D) -- 每个维度独立的门控权重
        return gate * a + (1 - gate) * b


class MSCADecoderLayer(nn.Module):
    """Single Multi-Scale Cross-Attention decoder layer.

    处理流程:
      1. 因果自注意力
      2. Stage 4 交叉注意力 (8x8, 高斯偏置)
      3. Stage 3 交叉注意力 (16x16, 中尺度)
      4. Stage 2 交叉注意力 (16x16 pooled, 局部/边界)
      5. 分层门控融合: S2+S3 -> 与 S4 融合 -> 视觉证据
      6. Graph 交叉注意力 (独立)
      7. 门控合并: 视觉 + 图 -> 最终输出
      8. FFN
    """

    def __init__(self, d_model=256, nhead=4, dim_feedforward=512, dropout=0.1,
                 s4_size=8, smooth=4.0, layer_index=0, graph_first=False):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.smooth = smooth
        self.layer_index = layer_index
        self.graph_first = graph_first

        if graph_first:
            self.scale_graph = nn.Parameter(torch.tensor(0.5))
            self.scale_visual = nn.Parameter(torch.tensor(1.0))

        # --- 1. Self-attention ---
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm_sa = nn.LayerNorm(d_model)
        self.dropout_sa = nn.Dropout(dropout)

        # --- 2. Stage 4 cross-attention (Gaussian-biased) ---
        self.cross_attn_s4 = GaussianMultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm_s4 = nn.LayerNorm(d_model)
        self.dropout_s4 = nn.Dropout(dropout)

        # Gaussian reference point predictors
        if layer_index == 0:
            self.point_ref = nn.Sequential(
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, 2),
            )
        self.point_offset = nn.Linear(d_model, 2 * nhead)
        self.point_scale = nn.Linear(d_model, 2 * nhead)
        self.norm_point = nn.LayerNorm(d_model)

        # 8x8 grid for Gaussian
        self.s4_size = s4_size
        grid_y, grid_x = torch.meshgrid(
            torch.arange(0, s4_size, dtype=torch.float),
            torch.arange(0, s4_size, dtype=torch.float),
            indexing='ij')
        grid = torch.stack((grid_x, grid_y), dim=2).reshape(-1, 2)
        self.register_buffer('grid_s4', grid)  # (64, 2)

        nn.init.zeros_(self.point_scale.weight)
        with torch.no_grad():
            nn.init.ones_(self.point_scale.bias)

        # --- 3. Stage 3 cross-attention (16x16, mid-scale) ---
        self.cross_attn_s3 = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm_s3 = nn.LayerNorm(d_model)
        self.dropout_s3 = nn.Dropout(dropout)

        # --- 4. Stage 2 cross-attention (16x16 pooled, local) ---
        self.cross_attn_s2 = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm_s2 = nn.LayerNorm(d_model)
        self.dropout_s2 = nn.Dropout(dropout)

        # --- 5. Hierarchical gated fusion ---
        self.gate_local_mid = GatedFusion(d_model)    # S2 + S3 -> local-mid
        self.gate_visual = GatedFusion(d_model)       # local-mid + S4 -> visual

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

    def _compute_gaussian(self, tgt, query_pos, bs, point_ref_previous):
        """计算 Stage 4 的高斯注意力偏置.

        Args:
            tgt: (L, B, D)
            query_pos: (L, B, D)
            bs: batch size
            point_ref_previous: (L, B, 2*nheads) or None
        Returns:
            gaussian: (L, 64, B*nheads)
            point_ref: (L, B, 2*nheads)
        """
        tgt_len = tgt.shape[0]
        out = self.norm_point(tgt + query_pos) if query_pos is not None else self.norm_point(tgt)

        if self.layer_index == 0:
            point_ref = self.point_ref(out).sigmoid() * (self.s4_size - 1)
            point_ref = point_ref.repeat(1, 1, self.nhead)
            # point_ref: (L, B, 2*nheads)
        else:
            point_ref = point_ref_previous

        offset = self.point_offset(out)
        point = (point_ref + offset).view(tgt_len, -1, 2)
        # point: (L, B*nheads, 2)

        scale = self.point_scale(out)
        scale = (scale * scale).view(tgt_len, -1, 2).unsqueeze(1)
        # scale: (L, 1, B*nheads, 2)

        grid = self.grid_s4.unsqueeze(0).unsqueeze(2)
        # grid: (1, 64, 1, 2)
        distance = ((point.unsqueeze(1) - grid).pow(2) * scale).sum(-1)
        # distance: (L, 64, B*nheads)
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
                point_ref_previous=None):
        """
        Args:
            tgt: (6, B, 256)
            mem_s4: (64, B, 256)   -- Stage 4 memory (8x8, 全局)
            mem_s3: (256, B, 256)  -- Stage 3 memory (16x16, 中尺度)
            mem_s2: (256, B, 256)  -- Stage 2 memory (32x32->16x16 pooled, 局部)
            graph_memory: (5+m, B, 256) -- 图记忆
            tgt_mask: (6, 6) 因果掩码
            tgt_key_padding_mask: (B, 6)
            pos_s4: (64, B, 256)  -- Stage 4 位置编码
            pos_s3: (256, B, 256) -- Stage 3 位置编码
            pos_s2: (256, B, 256) -- Stage 2 位置编码
            query_pos: (6, B, 256) -- 查询位置编码
            graph_pos: (5+m, 1, 256) -- 图位置编码
            point_ref_previous: Gaussian 参考点
        Returns:
            output: (6, B, 256)
            point_ref: (6, B, 2*nheads)
        """
        bs = tgt.shape[1]

        # ===== 1. Causal self-attention =====
        tgt2 = self.norm_sa(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2,
                              attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout_sa(tgt2)
        # tgt: (6, B, 256)

        if self.graph_first:
            # ===== Graph-First: graph cross-attn BEFORE visual =====
            tgt_n = self.norm_graph(tgt)
            out_graph = self.cross_attn_graph(
                query=self.with_pos_embed(tgt_n, query_pos),
                key=self.with_pos_embed(graph_memory, graph_pos),
                value=graph_memory)[0]
            tgt = tgt + self.scale_graph * self.dropout_graph(out_graph)

            # ===== Visual cross-attn (tgt is now graph-enriched) =====
            # Stage 4
            gaussian, point_ref = self._compute_gaussian(tgt, query_pos, bs, point_ref_previous)
            tgt_n = self.norm_s4(tgt)
            out_s4 = self.cross_attn_s4(
                query=self.with_pos_embed(tgt_n, query_pos),
                key=self.with_pos_embed(mem_s4, pos_s4),
                value=mem_s4,
                gaussian=[gaussian])[0]
            a_s4 = tgt + self.dropout_s4(out_s4)

            # Stage 3
            tgt_n = self.norm_s3(tgt)
            out_s3 = self.cross_attn_s3(
                query=self.with_pos_embed(tgt_n, query_pos),
                key=self.with_pos_embed(mem_s3, pos_s3),
                value=mem_s3)[0]
            a_s3 = tgt + self.dropout_s3(out_s3)

            # Stage 2
            tgt_n = self.norm_s2(tgt)
            out_s2 = self.cross_attn_s2(
                query=self.with_pos_embed(tgt_n, query_pos),
                key=self.with_pos_embed(mem_s2, pos_s2),
                value=mem_s2)[0]
            a_s2 = tgt + self.dropout_s2(out_s2)

            # Hierarchical gated fusion
            a_local_mid = self.gate_local_mid(a_s2, a_s3)
            a_visual = self.gate_visual(a_local_mid, a_s4)

            # Learnable scaling for visual residual
            tgt = tgt + self.scale_visual * (a_visual - tgt)

        else:
            # ===== 2. Stage 4 cross-attn (Gaussian-biased, 8x8 global) =====
            gaussian, point_ref = self._compute_gaussian(tgt, query_pos, bs, point_ref_previous)

            tgt_n = self.norm_s4(tgt)
            out_s4 = self.cross_attn_s4(
                query=self.with_pos_embed(tgt_n, query_pos),
                key=self.with_pos_embed(mem_s4, pos_s4),
                value=mem_s4,
                gaussian=[gaussian])[0]
            a_s4 = tgt + self.dropout_s4(out_s4)

            # ===== 3. Stage 3 cross-attn (16x16, mid-scale) =====
            tgt_n = self.norm_s3(tgt)
            out_s3 = self.cross_attn_s3(
                query=self.with_pos_embed(tgt_n, query_pos),
                key=self.with_pos_embed(mem_s3, pos_s3),
                value=mem_s3)[0]
            a_s3 = tgt + self.dropout_s3(out_s3)

            # ===== 4. Stage 2 cross-attn (16x16 pooled, local/boundary) =====
            tgt_n = self.norm_s2(tgt)
            out_s2 = self.cross_attn_s2(
                query=self.with_pos_embed(tgt_n, query_pos),
                key=self.with_pos_embed(mem_s2, pos_s2),
                value=mem_s2)[0]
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
        # tgt: (6, B, 256)

        return tgt, point_ref


class MSCADecoder(nn.Module):
    """Multi-Scale Cross-Attention Decoder.

    接收 Stage 2/3/4 三个尺度的空间 memory + 图 memory,
    经过 N 层 MSCADecoderLayer 解码.
    """

    def __init__(self, num_layers, d_model=256, nhead=4,
                 dim_feedforward=512, dropout=0.1,
                 s4_size=8, smooth=4.0, graph_first=False):
        super().__init__()
        self.layers = nn.ModuleList([
            MSCADecoderLayer(
                d_model=d_model, nhead=nhead,
                dim_feedforward=dim_feedforward, dropout=dropout,
                s4_size=s4_size, smooth=smooth,
                layer_index=i, graph_first=graph_first)
            for i in range(num_layers)
        ])
        self.num_layers = num_layers
        self.norm = nn.LayerNorm(d_model)  # pre-norm 架构最终需要一次 LN

    def forward(self, tgt, mem_s4, mem_s3, mem_s2, graph_memory,
                tgt_mask=None,
                tgt_key_padding_mask=None,
                pos_s4=None, pos_s3=None, pos_s2=None,
                query_pos=None,
                graph_pos=None):
        """
        Args:
            tgt: (6, B, 256)            -- 查询序列
            mem_s4: (64, B, 256)        -- Stage 4 memory
            mem_s3: (256, B, 256)       -- Stage 3 memory
            mem_s2: (256, B, 256)       -- Stage 2 memory (pooled)
            graph_memory: (5+m, B, 256) -- 图记忆
            tgt_mask: (6, 6)            -- 因果掩码
            tgt_key_padding_mask: (B, 6)
            pos_s4/s3/s2: 各尺度位置编码
            query_pos: (6, B, 256)
            graph_pos: (5+m, 1, 256)
        Returns:
            (6, B, 256) -- 解码器输出
        """
        output = tgt
        point_ref = None

        for layer in self.layers:
            output, point_ref = layer(
                output, mem_s4, mem_s3, mem_s2, graph_memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                pos_s4=pos_s4, pos_s3=pos_s3, pos_s2=pos_s2,
                query_pos=query_pos,
                graph_pos=graph_pos,
                point_ref_previous=point_ref)

        output = self.norm(output)
        return output


def build_msca_decoder(config):
    """Build MSCA decoder from config."""
    return MSCADecoder(
        num_layers=config.dec_layers,
        d_model=config.hidden_dim,
        nhead=config.nheads,
        dim_feedforward=config.dim_feedforward,
        dropout=config.dropout,
        s4_size=config.imgsize // 32,
        smooth=config.smooth,
        graph_first=getattr(config, 'graph_first_decoding', False),
    )
