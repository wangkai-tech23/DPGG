"""
Xception backbone wrapper for SeqDeepFake.

Provides 5-stage multi-scale extraction matching Xception's natural decomposition.

For img_size=256 input:
  shallow (root):     (B, 64,   128, 128)  -- 2 plain conv stem (stride 2, then 1)
  entry1:             (B, 128,  64,  64)   -- entry flow block 1
  entry2 (= mem_s2):  (B, 256,  32,  32)   -- entry flow block 2
  mid    (= mem_s3):  (B, 728,  16,  16)   -- entry flow block 3 + middle flow
  exit   (= mem_s4):  (B, 2048, 8,   8)    -- exit flow

Compared to Swin (96/192/384/768 across 64/32/16/8), Xception:
  - has an extra stage at 128×128 (root) with strong texture preservation
  - uses depthwise separable conv (better at high-frequency artifacts than self-attention)
  - has steeper channel growth (64→2048, 32×) for richer late-stage semantics

Output format: (B, C, H, W) (BCHW) — different from Swin's (B, L, C) (BLC).
SeqFakeFormer uses backbone.output_format to dispatch projections accordingly.
"""

import torch
import torch.nn as nn


class XceptionBackbone(nn.Module):
    """Xception backbone using timm's features_only mode for multi-scale extraction.

    timm's `xception41` matches the TF-slim Xception-41 architecture (also matches
    the local Xception-master/xception.py Xception41 implementation), so feature
    stages line up with the design above.

    Args:
        variant: 'xception41' (default), 'xception65', or 'xception' (Chollet original).
        pretrained: whether to load timm-provided ImageNet pretrained weights.
        out_indices: which feature stages to expose. Default (0,1,2,3,4) = all 5.
    """

    def __init__(self, variant='xception41', pretrained=True,
                 out_indices=(0, 1, 2, 3, 4), drop_path_rate=0.0,
                 pretrained_path=None):
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise ImportError(
                "timm is required for XceptionBackbone. Install with: pip install timm"
            ) from e

        self.variant = variant

        # If a local checkpoint path is provided, build the model with random init
        # then load weights manually. This avoids timm's auto-download.
        use_local_weights = pretrained_path is not None and pretrained_path != ""
        timm_pretrained = bool(pretrained) and not use_local_weights

        # Older timm (0.5.x/0.6.x) `XceptionAligned` does not accept `drop_path_rate`.
        # Only forward it when the user explicitly enables stochastic depth.
        create_kwargs = dict(
            pretrained=timm_pretrained,
            features_only=True,
            out_indices=out_indices,
        )
        if drop_path_rate and drop_path_rate > 0.0:
            create_kwargs['drop_path_rate'] = drop_path_rate
        try:
            self.model = timm.create_model(variant, **create_kwargs)
        except TypeError:
            # Defensive: if any kwarg is unsupported by this timm version, retry with the minimum.
            if 'drop_path_rate' in create_kwargs:
                create_kwargs.pop('drop_path_rate')
                self.model = timm.create_model(variant, **create_kwargs)
            else:
                raise

        if use_local_weights:
            self._load_local_pretrained(pretrained_path)

        # Read actual feature info from timm model (channels and downsample factors)
        self._channels = [info['num_chs'] for info in self.model.feature_info]
        self._reductions = [info['reduction'] for info in self.model.feature_info]

        # Sanity check: for Xception41 we expect [64, 128, 256, 728, 2048] @ [2, 4, 8, 16, 32]
        # For other variants the channels may differ. Print once for clarity.
        weight_src = ('local:' + pretrained_path) if use_local_weights \
            else ('timm-download' if timm_pretrained else 'random-init')
        print(f"[XceptionBackbone] variant={variant} weights={weight_src}")
        print(f"  feature channels: {self._channels}")
        print(f"  feature reductions: {self._reductions}")

    # ------------------------------------------------------------------
    # Local checkpoint loading
    # ------------------------------------------------------------------

    def _load_local_pretrained(self, path):
        """Load a locally-saved checkpoint into the timm features_only model.

        Accepts:
          - Raw state_dict (dict[str, Tensor])
          - {'state_dict': ...} or {'model': ...} wrappers (timm save format)
          - The full timm classification checkpoint (we strip head.* keys)

        timm's `features_only=True` rewrites the model so that the inner
        `XceptionAligned` is wrapped; its parameters live under the top-level
        names `stem.*`, `blocks.*`, `head.*` (head is removed in features_only).
        Direct `load_state_dict` on `self.model` works because timm preserves
        these names in features_only mode.
        """
        import os
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"XceptionBackbone: pretrained_path does not exist: {path}")

        ckpt = torch.load(path, map_location='cpu')
        if isinstance(ckpt, dict):
            if 'state_dict' in ckpt:
                state_dict = ckpt['state_dict']
            elif 'model' in ckpt:
                state_dict = ckpt['model']
            else:
                state_dict = ckpt
        else:
            state_dict = ckpt

        # Strip common prefixes that some saves add
        cleaned = {}
        for k, v in state_dict.items():
            nk = k
            if nk.startswith('module.'):
                nk = nk[len('module.'):]
            # In features_only mode the classifier head is absent — drop it
            if nk.startswith('head.') or nk.startswith('fc.'):
                continue
            cleaned[nk] = v

        # Remap nn.Sequential dotted-index keys ("stem.0.x") to underscored keys
        # ("stem_0.x") that newer timm (0.6+) uses internally for features_only
        # XceptionAligned. The released checkpoint
        # tf_xception_41-e6439c97.pth was saved by an older timm and uses dot
        # notation; without this remap 100% of weights silently fail to load.
        remapped, num_remap = self._remap_xception_keys(cleaned)
        if num_remap > 0:
            print(f"[XceptionBackbone] remapped {num_remap} keys "
                  f"(legacy dot-index -> underscored Sequential names)")

        msg = self.model.load_state_dict(remapped, strict=False)
        print(f"[XceptionBackbone] loaded local weights from {path}")
        if msg.missing_keys:
            mk = [k for k in msg.missing_keys if not (k.startswith('head.') or k.startswith('fc.'))]
            if mk:
                print(f"  Missing keys ({len(mk)}): first 5 = {mk[:5]}")
            else:
                print(f"  Missing keys: 0 (all matched)")
        if msg.unexpected_keys:
            print(f"  Unexpected keys ({len(msg.unexpected_keys)}): first 5 = {msg.unexpected_keys[:5]}")
        else:
            print(f"  Unexpected keys: 0")

    @staticmethod
    def _remap_xception_keys(state_dict):
        """Convert legacy timm key names to current ones.

        Old (timm <0.5):       stem.0.conv.weight,   blocks.0.shortcut.conv.weight
        New (timm 0.6+):       stem_0.conv.weight,   blocks_0.shortcut.conv.weight

        timm rewrote nn.Sequential / ModuleList top-level access from dotted
        index ("stem.0.x") to underscored ("stem_0.x") for `stem` and `blocks`
        only. Deeper indices inside custom blocks (e.g.
        `blocks_0.stack.conv1.x`) were never sequential indices and stay dotted.

        We rewrite ONLY the first dot-index after the top-level container name.
        """
        import re
        remapped = {}
        n = 0
        # Match "stem.<digits>." or "blocks.<digits>." at the start of the key
        pat = re.compile(r'^(stem|blocks)\.(\d+)\.')
        for k, v in state_dict.items():
            m = pat.match(k)
            if m:
                container, idx = m.group(1), m.group(2)
                rest = k[len(f'{container}.{idx}.'):]
                new_k = f'{container}_{idx}.{rest}'
                remapped[new_k] = v
                n += 1
            else:
                remapped[k] = v
        return remapped, n

    # ------------------------------------------------------------------
    # Backbone interface (mirrors SwinBackbone API)
    # ------------------------------------------------------------------

    @property
    def num_channels(self):
        """Channels of the deepest feature (used for proj_s4)."""
        return self._channels[-1]  # 2048

    @property
    def shallow_channels(self):
        """Channels of the feature used for graph-branch fusion (root output)."""
        return self._channels[0]  # 64

    @property
    def stage_channels(self):
        """Channels for the three multi-scale memories consumed by MSCA decoder.

        Returns: [C_s2, C_s3, C_s4] e.g. [256, 728, 2048] for Xception41.
        Order matches SwinBackbone's stage_channels = [192, 384, 768].
        """
        return [self._channels[2], self._channels[3], self._channels[4]]

    @property
    def output_format(self):
        """SeqFakeFormer uses this to choose Linear vs Conv projections."""
        return 'bchw'

    @property
    def fusion_resolution(self):
        """Spatial size of F_fuse used by graph branch (β-scheme: 128×128)."""
        return 128

    # ------------------------------------------------------------------
    # Forward methods
    # ------------------------------------------------------------------

    def forward_multiscale(self, x):
        """Extract 5 stages.

        Args:
            x: (B, 3, 256, 256)
        Returns:
            shallow: (B, 64, 128, 128)   -- root, used as fusion input
            entry1:  (B, 128, 64, 64)    -- currently unused by MSCA (reserved for future use)
            entry2:  (B, 256, 32, 32)    -- mem_s2 source
            mid:     (B, 728, 16, 16)    -- mem_s3 source
            exit:    (B, 2048, 8, 8)     -- mem_s4 source
        """
        feats = self.model(x)
        return tuple(feats)

    def forward(self, x):
        """Return only the deepest feature (matches SwinBackbone.forward)."""
        return self.forward_multiscale(x)[-1]

    def forward_with_shallow(self, x):
        """Return (shallow, deep) — matches SwinBackbone.forward_with_shallow signature."""
        feats = self.forward_multiscale(x)
        return feats[0], feats[-1]


def build_xception_backbone(config):
    """Build Xception backbone from config.

    Reads from config.xception sub-dict (with sensible defaults).

    Config keys (under "xception"):
      - variant: 'xception41' | 'xception65' | 'xception' (default: xception41)
      - pretrained: True/False — try timm auto-download (default: True)
      - pretrained_path: optional local .pth path. If provided, overrides timm
        auto-download and loads from this file instead.
      - drop_path_rate: stochastic depth rate, only used if > 0 (default: 0.0)
    """
    xcep_cfg = getattr(config, 'xception', {}) or {}

    variant = xcep_cfg.get('variant', 'xception41')
    pretrained = xcep_cfg.get('pretrained', True)
    drop_path_rate = xcep_cfg.get('drop_path_rate', 0.0)
    pretrained_path = xcep_cfg.get('pretrained_path', None)

    return XceptionBackbone(
        variant=variant,
        pretrained=pretrained,
        drop_path_rate=drop_path_rate,
        pretrained_path=pretrained_path,
    )
