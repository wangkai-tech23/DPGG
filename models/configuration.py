import json

class Config(object):
    def __init__(self, config_file):
        with open(config_file) as f:
            cfgs = json.load(f)

        # Learning Rates
        self.lr_backbone = cfgs["optimizer"]["lr_backbone"]
        self.lr = cfgs["optimizer"]["lr"]

        # Epochs
        self.epochs = cfgs["optimizer"]["epochs"]
        self.warmup = cfgs["optimizer"]["warmup"]
        self.warmup_epochs = cfgs["optimizer"]["warmup_epochs"]
        self.lr_milestones = cfgs["optimizer"]["lr_milestones"]

        self.start_epoch = cfgs["optimizer"]["start_epoch"]
        self.weight_decay = cfgs["optimizer"]["weight_decay"]
        self.lr_drop = cfgs["optimizer"].get("lr_drop", 30)
        self.scheduler = cfgs["optimizer"].get("scheduler", "step")

        # Backbone
        # resnet34 resnet50 swin_base
        self.backbone = cfgs["backbone"]["network"]

        # Unified backbone selector (preferred over use_swin_backbone going forward).
        # Possible values: 'resnet' (default, original ECCV path), 'swin', 'xception'.
        # If absent, fall back to use_swin_backbone for backwards compatibility.
        backbone_type = cfgs.get("backbone", {}).get("type", None)

        # Dual-branch module switches (default: all False for baseline compatibility)
        self.use_swin_backbone = cfgs.get("dual_branch", {}).get("use_swin_backbone", False)
        if backbone_type is None:
            backbone_type = 'swin' if self.use_swin_backbone else 'resnet'
        self.backbone_type = backbone_type
        # Keep use_swin_backbone in sync for legacy code that reads it directly
        self.use_swin_backbone = (self.backbone_type in ('swin', 'xception'))
        self.use_bayar_branch = cfgs.get("dual_branch", {}).get("use_bayar_branch", False)
        self.artifact_extractor = cfgs.get("dual_branch", {}).get("artifact_extractor", "bayar")
        self.use_graph_branch = cfgs.get("dual_branch", {}).get("use_graph_branch", False)
        self.use_msca = cfgs.get("dual_branch", {}).get("use_msca", False)
        self.msca_version = cfgs.get("dual_branch", {}).get("msca_version", 1)
        self.use_reverse_prediction = cfgs.get("dual_branch", {}).get("use_reverse_prediction", False)

        # Hierarchical graph builder params
        self.n_per_part = cfgs.get("dual_branch", {}).get("n_per_part", 3)
        self.m_context = cfgs.get("dual_branch", {}).get("m_context", 4)
        self.k_neighbors = cfgs.get("dual_branch", {}).get("k_neighbors", 5)
        self.graph_enc_layers = cfgs.get("dual_branch", {}).get("graph_enc_layers", 2)
        self.graph_enc_heads = cfgs.get("dual_branch", {}).get("graph_enc_heads", 8)
        self.use_multiscale_graph = cfgs.get("dual_branch", {}).get("use_multiscale_graph", False)

        # SMCL (Sequential Manipulations Contrastive Learning)
        self.use_smcl = cfgs.get("dual_branch", {}).get("use_smcl", False)
        self.smcl_temperature = cfgs.get("dual_branch", {}).get("smcl_temperature", 0.07)
        self.smcl_weight = cfgs.get("dual_branch", {}).get("smcl_weight", 0.01)
        self.use_hidden_smcl = cfgs.get("dual_branch", {}).get("use_hidden_smcl", False)
        self.use_position_aware_smcl = cfgs.get("dual_branch", {}).get("use_position_aware_smcl", False)

        # Cover-aware sequence loss
        self.use_cover_focal_loss = cfgs.get("dual_branch", {}).get("use_cover_focal_loss", False)
        self.cover_loss_alpha = cfgs.get("dual_branch", {}).get("cover_loss_alpha", 0.2)
        self.cover_focal_gamma = cfgs.get("dual_branch", {}).get("cover_focal_gamma", 1.0)
        self.cover_k_weight_beta = cfgs.get("dual_branch", {}).get("cover_k_weight_beta", 0.05)

        # Multi-task learning: part classification
        self.use_part_cls = cfgs.get("dual_branch", {}).get("use_part_cls", False)
        self.part_cls_weight = cfgs.get("dual_branch", {}).get("part_cls_weight", 0.1)

        # Graph-First Decoding: graph cross-attn before visual, with learnable scaling
        self.graph_first_decoding = cfgs.get("dual_branch", {}).get("graph_first_decoding", False)

        # Swin backbone config
        self.swin = cfgs.get("swin", {})

        # Xception backbone config
        self.xception = cfgs.get("xception", {})

        # Mask directory for graph branch
        self.mask_dir = cfgs.get("dual_branch", {}).get("mask_dir", None)

        if self.use_swin_backbone:
            # Swin backbone: no dilation needed, position embedding still needed
            self.dilation = False
            self.position_embedding = cfgs["backbone"].get("position_embedding", "sine")
            self.Frozen_BatchNorm2d = cfgs["backbone"].get("Frozen_BatchNorm2d", False)
        else:
            if self.backbone == 'resnet50' or self.backbone == 'resnet101':
                self.dilation = True
            elif self.backbone == 'resnet34' or self.backbone == 'resnet18':
                self.dilation = False
            else:
                raise ValueError(f"{self.backbone} is not a supported backbone!")
            self.position_embedding = cfgs["backbone"]["position_embedding"]
            self.Frozen_BatchNorm2d = cfgs["backbone"]["Frozen_BatchNorm2d"]

        # Basic
        self.batch_size = cfgs["optimizer"]["batch_size"]
        self.clip_max_norm = cfgs["optimizer"]["clip_max_norm"]
        self.accumulation_steps = cfgs["optimizer"].get("accumulation_steps", 1)

        # Transformer
        self.SOS_token_id = cfgs["transformer"]["SOS_token_id"]
        self.EOS_token_id = cfgs["transformer"]["EOS_token_id"]
        self.PAD_token_id = cfgs["transformer"]["PAD_token_id"]

        self.smooth = cfgs["transformer"]["smooth"]
        self.dynamic_scale = cfgs["transformer"]["dynamic_scale"]

        self.max_position_embeddings = cfgs["transformer"]["max_position_embeddings"]
        self.vocab_size = cfgs["transformer"]["vocab_size"]


        self.layer_norm_eps = cfgs["transformer"]["layer_norm_eps"]
        self.dropout = cfgs["transformer"]["dropout"]

        self.hidden_dim = cfgs["transformer"]["hidden_dim"]
        self.enc_layers = cfgs["transformer"]["enc_layers"]
        self.dec_layers = cfgs["transformer"]["dec_layers"]
        self.dim_feedforward = cfgs["transformer"]["dim_feedforward"]
        self.nheads = cfgs["transformer"]["nheads"]
        self.pre_norm = cfgs["transformer"]["pre_norm"]

        # Dataset
        self.imgsize = cfgs["dataset"]["imgsize"]