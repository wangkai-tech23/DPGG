"""
Relation Encoder: 2-layer standard self-attention encoder.

Takes node features Z (B, 5, D) and models inter-node relationships,
outputting F_graph (B, 5, D).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationEncoderLayer(nn.Module):
    """Standard Transformer encoder layer for graph node features."""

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
        单层自注意力: 每个节点与其余4个节点交互, 学习非对称依赖权重.

        Args:
            src: (N=5, B, D=256) -- 节点特征 (序列优先格式)
        Returns:
            (N=5, B, D=256) -- 关系增强后的节点特征
        """
        # Pre-norm + 自注意力: 5个节点互相attend, 建模覆盖关系
        src2 = self.norm1(src)
        # src2: (5, B, 256)
        src2 = self.self_attn(src2, src2, src2)[0]
        # src2: (5, B, 256) -- 自注意力输出, 每个节点融合了其他节点的信息
        # 注意力权重矩阵(5x5)编码了部位间的关系强度
        src = src + self.dropout1(src2)
        # src: (5, B, 256) -- 残差连接

        # Pre-norm + FFN
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(F.relu(self.linear1(src2))))
        # FFN: 256 -> 1024 -> 256, 增加表达能力
        src = src + self.dropout2(src2)
        # src: (5, B, 256) -- 残差连接
        return src


class RelationEncoder(nn.Module):
    """
    2-layer self-attention encoder for modeling inter-node relationships.

    Input: Z (B, 5, D) node features
    Output: F_graph (B, 5, D) relation-enhanced node features
    """

    def __init__(self, d_model=256, nhead=4, num_layers=2, dropout=0.1, dim_feedforward=1024):
        super().__init__()
        self.layers = nn.ModuleList([
            RelationEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, node_features):
        """
        2层自注意力关系编码器: 对5个部位节点进行两轮全局交互,
        使每个节点的表示中编码进与其他部位的"覆盖-被覆盖"关系.

        Args:
            node_features: (B, 5, 256) -- MaskPooling输出的5个部位节点特征
        Returns:
            (B, 5, 256) -- 关系增强后的图特征 F_graph
        """
        # 转为序列优先: (5, B, 256), 适配nn.MultiheadAttention的输入格式
        x = node_features.permute(1, 0, 2)
        # x: (5, B, 256)

        # 逐层通过自注意力编码器 (共2层)
        for layer in self.layers:
            x = layer(x)
        # x: (5, B, 256) -- 经过2轮节点间交互后的特征
        # 此时每个节点不仅包含自身区域的特征, 还融合了与其他4个部位的关系信息

        x = self.norm(x)
        # x: (5, B, 256) -- 最终LayerNorm

        # 转回batch优先: (B, 5, 256)
        return x.permute(1, 0, 2)
        # 输出即技术方案中的 F_graph ∈ R^{5×256}
