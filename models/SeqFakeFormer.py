import torch
from torch import nn
import torch.nn.functional as F

from tools.utils import NestedTensor, nested_tensor_from_tensor_list
from .backbone import build_backbone
from .transformer_SECA import build_transformer


class SeqFakeFormer(nn.Module):
    def __init__(self, backbone, transformer, hidden_dim, vocab_size, imgsize,
                 config=None):
        super().__init__()
        self.backbone = backbone
        self.imgsize = imgsize
        self.hidden_dim = hidden_dim

        # Config-driven flags
        self.use_swin_backbone = getattr(config, 'use_swin_backbone', False)
        self.backbone_type = getattr(config, 'backbone_type',
                                     'swin' if self.use_swin_backbone else 'resnet')
        self.use_bayar_branch = getattr(config, 'use_bayar_branch', False)
        self.use_graph_branch = getattr(config, 'use_graph_branch', False)
        self.use_msca = getattr(config, 'use_msca', False)
        self.nheads = getattr(config, 'nheads', 4)

        # Backbone output format: 'blc' (Swin) or 'bchw' (Xception/ResNet).
        # Used to pick Linear vs 1x1 Conv projections.
        self.backbone_format = getattr(backbone, 'output_format', 'blc')
        # Spatial size of F_fuse (graph fusion). Swin uses 64; Xception β-scheme uses 128.
        self.fusion_resolution = getattr(backbone, 'fusion_resolution', 64)

        if self.use_swin_backbone:
            # Stage 4 投影: 768 -> 256 (Swin) 或 2048 -> 256 (Xception)
            if self.backbone_format == 'bchw':
                self.proj_s4 = nn.Conv2d(backbone.num_channels, hidden_dim, kernel_size=1)
            else:
                self.proj_s4 = nn.Linear(backbone.num_channels, hidden_dim)
            self.transformer = None

            from .transformer_SECA import DecoderEmbeddings, TransformerDecoder, TransformerDecoderLayer, generate_square_subsequent_mask
            self.embeddings = DecoderEmbeddings(config)
            self.generate_square_subsequent_mask = generate_square_subsequent_mask

            if self.use_msca:
                # 多尺度投影:
                #   Swin Stage 2 (192->256), Stage 3 (384->256)
                #   Xception entry2 (256->256), middle (728->256)
                stage_ch = backbone.stage_channels  # Swin: [192, 384, 768] / Xcep: [256, 728, 2048]
                if self.backbone_format == 'bchw':
                    self.proj_s2 = nn.Conv2d(stage_ch[0], hidden_dim, kernel_size=1)
                    self.proj_s3 = nn.Conv2d(stage_ch[1], hidden_dim, kernel_size=1)
                else:
                    self.proj_s2 = nn.Linear(stage_ch[0], hidden_dim)
                    self.proj_s3 = nn.Linear(stage_ch[1], hidden_dim)

                msca_version = getattr(config, 'msca_version', 1)
                if msca_version == 2:
                    from .transformer_msca_v2 import build_msca_v2_decoder
                    self.decoder = build_msca_v2_decoder(config)
                else:
                    from .transformer_msca import build_msca_decoder
                    self.decoder = build_msca_decoder(config)
            else:
                # 仅用 Stage 4 的 SECA 解码器 (baseline 兼容)
                decoder_layers = []
                for layer_index in range(config.dec_layers):
                    decoder_layer = TransformerDecoderLayer(
                        config.dynamic_scale, config.smooth, layer_index,
                        hidden_dim, config.nheads, config.dim_feedforward,
                        config.dropout, "relu", config.pre_norm)
                    decoder_layers.append(decoder_layer)
                decoder_norm = nn.LayerNorm(hidden_dim)
                self.decoder = TransformerDecoder(
                    decoder_layers, config.dec_layers, decoder_norm,
                    return_intermediate=False)

            from .position_encoding import PositionEmbeddingSine
            self.pos_encoder = PositionEmbeddingSine(hidden_dim // 2, normalize=True)
        else:
            # Original ResNet path
            self.input_proj = nn.Conv2d(
                backbone.num_channels, hidden_dim, kernel_size=1)
            self.transformer = transformer

        # BayarConv + Graph branch modules
        if self.use_bayar_branch:
            from .graph_branch import NoiseExtractor, NPRExtractor, HybridArtifactExtractor, FeatureFusion
            artifact_extractor = getattr(config, 'artifact_extractor', 'bayar')
            artifact_out = 128
            target_size = self.fusion_resolution  # 64 for Swin, 128 for Xception (β)
            if artifact_extractor == 'npr':
                self.noise_extractor = NPRExtractor(out_channels=artifact_out, target_size=target_size)
            elif artifact_extractor == 'hybrid':
                self.noise_extractor = HybridArtifactExtractor(out_channels=artifact_out, target_size=target_size)
            elif artifact_extractor == 'bayar':
                self.noise_extractor = NoiseExtractor(out_channels=artifact_out, target_size=target_size)
            else:
                raise ValueError(f"Unsupported artifact_extractor: {artifact_extractor}")
            self.feature_fusion = FeatureFusion(
                in_channels=artifact_out + backbone.shallow_channels,  # 128+96=224 (Swin) or 128+64=192 (Xcep)
                out_channels=hidden_dim)  # 256

            if self.use_graph_branch:
                # 层级异常感知图构建器 (替代 MaskPooling + RelationEncoder)
                from .graph_branch import HierarchicalGraphBuilder
                self.graph_builder = HierarchicalGraphBuilder(
                    feat_dim=hidden_dim,
                    n_per_part=getattr(config, 'n_per_part', 3),
                    m_context=getattr(config, 'm_context', 4),
                    k_neighbors=getattr(config, 'k_neighbors', 5),
                    num_parts=5,
                    enc_layers=getattr(config, 'graph_enc_layers', 2),
                    enc_heads=getattr(config, 'graph_enc_heads', 8),
                    dropout=config.dropout,
                    use_multiscale=getattr(config, 'use_multiscale_graph', False),
                )
            else:
                # 无关系编码时退化为简单掩码池化
                from .graph_branch import MaskPooling
                self.mask_pooling = MaskPooling(num_nodes=5)

        self.mlp = MLP(hidden_dim, 512, vocab_size, 3)

        # Multi-task learning: part classification auxiliary head
        self.use_part_cls = getattr(config, 'use_part_cls', False)
        if self.use_part_cls:
            # 5个部位的二分类head，从decoder hidden states预测每个部位是否被操纵
            self.part_cls_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 2, 5),  # 5个部位
            )

    def forward(self, samples, target, target_mask, node_masks=None, return_hidden=False, return_part_logits=False):
        """
        Args:
            samples: NestedTensor or raw tensor (B, 3, H, W)
            target: (B, 6) token ids
            target_mask: (B, 6) padding mask
            node_masks: (B, 5, 64, 64) optional pre-computed node masks
            return_hidden: whether to also return decoder hidden states
            return_part_logits: whether to return part classification logits (for multi-task learning)
        """
        if self.use_swin_backbone:
            return self._forward_swin(samples, target, target_mask, node_masks, return_hidden, return_part_logits)
        else:
            return self._forward_resnet(samples, target, target_mask, return_hidden, return_part_logits)

    def _forward_resnet(self, samples, target, target_mask, return_hidden=False, return_part_logits=False):
        """Original ResNet + Transformer Encoder + SECA Decoder path."""
        if not isinstance(samples, NestedTensor):
            samples = nested_tensor_from_tensor_list(self.imgsize, samples)

        features, pos = self.backbone(samples)
        src, mask = features[-1].decompose()
        assert mask is not None

        h_w = torch.tensor([self.imgsize, self.imgsize]).repeat(src.shape[0], 1).to(src.device)
        h_w = h_w.unsqueeze(0)

        hs = self.transformer(self.input_proj(src), mask,
                              pos[-1], target, target_mask, h_w)

        hidden = hs.permute(1, 0, 2)
        out = self.mlp(hidden)

        # Multi-task: part classification
        part_logits = None
        if return_part_logits and self.use_part_cls:
            # 使用decoder hidden states的平均池化作为全局表示
            # hidden: (B, 6, 256), 对序列维度平均池化 → (B, 256)
            hidden_pooled = hidden.mean(dim=1)  # (B, 256)
            part_logits = self.part_cls_head(hidden_pooled)  # (B, 5)

        if return_hidden:
            if return_part_logits:
                return out, hidden, part_logits
            return out, hidden
        if return_part_logits:
            return out, part_logits
        return out

    def _make_pos_embed(self, memory_2d, mask, h, w):
        """为任意尺寸的 2D 特征图生成正弦位置编码.

        Args:
            memory_2d: (B, D, H, W) -- 2D 特征图
            mask: (B, H, W) -- bool 掩码
            h, w: 空间尺寸
        Returns:
            pos: (H*W, B, D) -- 序列优先的位置编码
            mask_flat: (B, H*W)
        """
        nested = NestedTensor(memory_2d, mask)
        pos = self.pos_encoder(nested)       # (B, D, H, W)
        pos = pos.flatten(2).permute(2, 0, 1)  # (H*W, B, D)
        mask_flat = mask.flatten(1)             # (B, H*W)
        return pos, mask_flat

    def _forward_swin(self, samples, target, target_mask, node_masks=None, return_hidden=False, return_part_logits=False):
        """Multi-scale backbone path (Swin or Xception) with MSCA decoder.

        This method handles both Swin (BLC) and Xception (BCHW) backbones.
        Backbone format dispatch (BLC vs BCHW) is via self.backbone_format.

        数据流 (imgsize=256, hidden_dim=256):
          x: (B, 3, 256, 256)
          │
          ├─ backbone.forward_multiscale(x) -> 4 stages (Swin) / 5 stages (Xception)
          │   For Xception we drop entry1 (64×64) since MSCA only needs 3 scales.
          │
          ├─ proj_s2/s3/s4 (Linear if BLC, 1x1 Conv if BCHW)
          │   ├─ mem_s2: 16x16, 256ch
          │   ├─ mem_s3: 16x16, 256ch
          │   └─ mem_s4:  8x8,  256ch
          │
          ├─ Graph branch (use_bayar_branch)
          │   ├─ artifact extractor -> noise: (B, 128, R, R)
          │   ├─ Fusion -> F_fuse: (B, 256, R, R)  where R = fusion_resolution
          │   └─ HierarchicalGraphBuilder -> F_graph: (B, 5+m, 256)
          │
          └─ MSCA Decoder -> hs(6,B,256) -> MLP -> (B, 6, vocab_size)
        """
        # ===== 1. 提取原始图像 =====
        if isinstance(samples, NestedTensor):
            x = samples.tensors
        else:
            x = samples
        bs = x.shape[0]

        # ===== 2. backbone 多尺度特征 =====
        if self.use_msca:
            feats = self.backbone.forward_multiscale(x)
            if self.backbone_format == 'bchw':
                # Xception: (shallow, entry1, entry2, middle, exit). Skip entry1 (64×64)
                # since MSCA only consumes 3 scales (s2=32, s3=16, s4=8).
                shallow_feat, _entry1, stage2_raw, stage3_raw, stage4_raw = feats
            else:
                # Swin: (shallow, stage1, stage2, stage4)
                shallow_feat, stage2_raw, stage3_raw, stage4_raw = feats
        elif self.use_bayar_branch:
            shallow_feat, stage4_raw = self.backbone.forward_with_shallow(x)
        else:
            stage4_raw = self.backbone(x)

        # ===== 3. Stage 4 投影与位置编码 =====
        h4, w4 = self.imgsize // 32, self.imgsize // 32  # 8, 8

        if self.backbone_format == 'bchw':
            # Xception: stage4_raw is (B, 2048, 8, 8). proj_s4 is 1x1 Conv.
            mem_s4_2d = self.proj_s4(stage4_raw)                       # (B, 256, 8, 8)
            mem_s4 = mem_s4_2d.flatten(2).permute(0, 2, 1)             # (B, 64, 256)
        else:
            # Swin: stage4_raw is (B, 64, 768). proj_s4 is Linear.
            mem_s4 = self.proj_s4(stage4_raw)                          # (B, 64, 256)
            mem_s4_2d = mem_s4.view(bs, h4, w4, self.hidden_dim).permute(0, 3, 1, 2)

        mask_s4 = torch.zeros(bs, h4, w4, dtype=torch.bool, device=x.device)
        pos_s4, mask_s4_flat = self._make_pos_embed(mem_s4_2d, mask_s4, h4, w4)
        mem_s4_seq = mem_s4.permute(1, 0, 2)                           # (64, B, 256)

        if self.use_msca:
            # ===== Stage 2 投影 (target spatial: 16x16) =====
            if self.backbone_format == 'bchw':
                # Xception entry2: (B, 256, 32, 32) -- pool to 16x16
                s2_2d_raw = stage2_raw  # already BCHW
                s2_pooled = F.adaptive_avg_pool2d(s2_2d_raw, (16, 16)) # (B, 256, 16, 16)
                mem_s2_2d = self.proj_s2(s2_pooled)                    # (B, 256, 16, 16)
                mem_s2 = mem_s2_2d.flatten(2).permute(0, 2, 1)         # (B, 256, 256)
            else:
                # Swin Stage1 raw: (B, 1024, 192) -- 32x32
                h2, w2 = self.imgsize // 8, self.imgsize // 8          # 32, 32
                s2_2d = stage2_raw.view(bs, h2, w2, -1).permute(0, 3, 1, 2)
                s2_pooled = F.adaptive_avg_pool2d(s2_2d, (16, 16))     # (B, 192, 16, 16)
                s2_flat = s2_pooled.flatten(2).permute(0, 2, 1)        # (B, 256, 192)
                mem_s2 = self.proj_s2(s2_flat)                         # (B, 256, 256)
                mem_s2_2d = mem_s2.view(bs, 16, 16, self.hidden_dim).permute(0, 3, 1, 2)

            mask_s2 = torch.zeros(bs, 16, 16, dtype=torch.bool, device=x.device)
            pos_s2, _ = self._make_pos_embed(mem_s2_2d, mask_s2, 16, 16)
            mem_s2_seq = mem_s2.permute(1, 0, 2)                       # (256, B, 256)

            # ===== Stage 3 投影 (target spatial: 16x16, no pool needed) =====
            if self.backbone_format == 'bchw':
                # Xception middle: (B, 728, 16, 16)
                mem_s3_2d = self.proj_s3(stage3_raw)                   # (B, 256, 16, 16)
                mem_s3 = mem_s3_2d.flatten(2).permute(0, 2, 1)         # (B, 256, 256)
            else:
                # Swin Stage2 raw: (B, 256, 384) -- 16x16
                mem_s3 = self.proj_s3(stage3_raw)                      # (B, 256, 256)
                mem_s3_2d = mem_s3.view(bs, 16, 16, self.hidden_dim).permute(0, 3, 1, 2)

            mask_s3 = torch.zeros(bs, 16, 16, dtype=torch.bool, device=x.device)
            pos_s3, _ = self._make_pos_embed(mem_s3_2d, mask_s3, 16, 16)
            mem_s3_seq = mem_s3.permute(1, 0, 2)                       # (256, B, 256)

        # ===== 4. 解码器输入: 序列嵌入 =====
        word_embed = self.embeddings.word_embeddings(target)
        word_embed = self.embeddings.LayerNorm(word_embed)
        word_embed = self.embeddings.dropout(word_embed)
        tgt = word_embed.permute(1, 0, 2)                              # (6, B, 256)

        query_embed = self.embeddings.position_embeddings.weight.unsqueeze(1).repeat(1, bs, 1)

        # ===== 5. 图分支 =====
        F_graph = None
        graph_pos = None
        if self.use_bayar_branch:
            if node_masks is None:
                raise ValueError(
                    "node_masks is required when use_bayar_branch=True.")

            R = self.fusion_resolution
            noise_feat = self.noise_extractor(x)                       # (B, 128, R, R)

            # Convert shallow_feat to BCHW at fusion_resolution.
            if self.backbone_format == 'bchw':
                # Xception root output is already (B, 64, 128, 128)
                shallow_2d = shallow_feat
                if shallow_2d.shape[-2:] != (R, R):
                    shallow_2d = F.interpolate(shallow_2d, size=(R, R), mode='bilinear', align_corners=False)
            else:
                # Swin shallow is (B, 4096, 96) at 64x64
                shallow_2d = shallow_feat.view(bs, 64, 64, self.backbone.shallow_channels).permute(0, 3, 1, 2)
                if R != 64:
                    shallow_2d = F.interpolate(shallow_2d, size=(R, R), mode='bilinear', align_corners=False)

            # node_masks come from disk at the resolution generate_masks.py was run with;
            # if it doesn't match R, upsample/downsample with nearest for binary preservation.
            if node_masks.shape[-2:] != (R, R):
                node_masks = F.interpolate(node_masks, size=(R, R), mode='nearest')

            F_fuse = self.feature_fusion(noise_feat, shallow_2d)       # (B, 256, R, R)

            if self.use_graph_branch:
                F_part, F_ctx, F_graph, graph_pos = self.graph_builder(
                    F_fuse, node_masks,
                    mem_s2_2d=mem_s2_2d if self.use_msca else None,
                    mem_s3_2d=mem_s3_2d if self.use_msca else None,
                    mem_s4_2d=mem_s4_2d,
                )
            else:
                F_graph = self.mask_pooling(F_fuse, node_masks)

        # ===== 6. 解码器 =====
        tgt_mask_causal = self.generate_square_subsequent_mask(len(tgt)).to(tgt.device)
        # tgt_mask_causal: (6, 6)

        if self.use_msca:
            # 多尺度解码器
            if F_graph is None:
                raise ValueError(
                    "use_msca=True requires graph features. "
                    "Ensure use_bayar_branch=True and use_graph_branch=True.")

            X_g = F_graph.permute(1, 0, 2)
            # X_g: (5+m, B, 256) -- 图记忆, 序列优先

            hs = self.decoder(
                tgt=tgt,                          # (6, B, 256)
                mem_s4=mem_s4_seq,                # (64, B, 256)  Stage 4 全局
                mem_s3=mem_s3_seq,                # (256, B, 256) Stage 3 中尺度
                mem_s2=mem_s2_seq,                # (256, B, 256) Stage 2 局部
                graph_memory=X_g,                 # (5+m, B, 256) 图记忆
                tgt_mask=tgt_mask_causal,         # (6, 6)
                tgt_key_padding_mask=target_mask, # (B, 6)
                pos_s4=pos_s4,                    # (64, B, 256)
                pos_s3=pos_s3,                    # (256, B, 256)
                pos_s2=pos_s2,                    # (256, B, 256)
                query_pos=query_embed,            # (6, B, 256)
                graph_pos=graph_pos,              # (5+m, 1, 256)
            )
            # hs: (6, B, 256)
        else:
            # SECA baseline (仅 Stage 4)
            h_w = torch.tensor([self.imgsize, self.imgsize]).repeat(bs, 1).to(x.device)
            h_w = h_w.unsqueeze(0)

            grid_y, grid_x = torch.meshgrid(
                torch.arange(0, h4, device=x.device),
                torch.arange(0, w4, device=x.device),
                indexing='ij')
            grid = torch.stack((grid_x, grid_y), 2).float()
            grid = grid.reshape(-1, 2).unsqueeze(1)
            grid = grid.repeat(1, bs * self.nheads, 1)

            hs = self.decoder(
                grid, h_w, tgt, mem_s4_seq,
                tgt_mask=tgt_mask_causal,
                memory_key_padding_mask=mask_s4_flat,
                tgt_key_padding_mask=target_mask,
                pos=pos_s4,
                query_pos=query_embed,
            )
            # hs: (6, B, 256)

        # ===== 7. MLP 分类头 =====
        hidden = hs.permute(1, 0, 2)
        out = self.mlp(hidden)
        # out: (B, 6, vocab_size)

        # Multi-task: part classification
        part_logits = None
        if return_part_logits and self.use_part_cls:
            # 使用decoder hidden states的平均池化作为全局表示
            # hidden: (B, 6, 256), 对序列维度平均池化 → (B, 256)
            hidden_pooled = hidden.mean(dim=1)  # (B, 256)
            part_logits = self.part_cls_head(hidden_pooled)  # (B, 5)

        if return_hidden:
            if return_part_logits:
                return out, hidden, part_logits
            return out, hidden
        if return_part_logits:
            return out, part_logits
        return out


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k)
                                    for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def build_model(config):

    backbone = build_backbone(config)

    if getattr(config, 'use_swin_backbone', False):
        transformer = None
    else:
        transformer = build_transformer(config)

    model = SeqFakeFormer(backbone, transformer, config.hidden_dim, config.vocab_size, config.imgsize,
                          config=config)

    return model
