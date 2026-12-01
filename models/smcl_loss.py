"""
Sequential Manipulations Contrastive Learning (SMCL) Loss.

Based on TSOM (IJCV 2024) Section 3.4, with bug fixes:
  - Correct feature-target alignment (batch-major ordering)
  - Exclude PAD/EOS tokens from contrastive computation
  - Numerical stability via log-sum-exp trick
  - Dynamic normalization instead of hardcoded batch size

Core idea:
  Same manipulation in different faces → pull features together
  Different manipulations (within or across faces) → push features apart
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SMCLLoss(nn.Module):
    """Sequential Manipulations Contrastive Learning Loss.

    Operates on decoder token features.
    Positive pairs: tokens with the same manipulation category.
    If position_aware=True, positives must also have the same decoder position.

    Args:
        temperature: contrastive temperature (default 0.07, from TSOM)
        eos_token_id: EOS token id to exclude
        pad_token_id: PAD token id to exclude
        position_aware: whether to require same decoder position for positives
    """

    def __init__(self, temperature=0.07, eos_token_id=6, pad_token_id=7, position_aware=False):
        super().__init__()
        self.temperature = temperature
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.position_aware = position_aware

    def forward(self, features, targets):
        """
        Args:
            features: (B, seq_len, D) -- decoder hidden features or output logits
            targets:  (B, seq_len)   -- ground truth token ids (after SOS removed)
        Returns:
            scalar loss
        """
        B, seq_len = targets.shape
        positions = torch.arange(seq_len, device=targets.device).unsqueeze(0).expand(B, -1)

        features = features.reshape(-1, features.size(-1))
        targets = targets.contiguous().view(-1)
        positions = positions.contiguous().view(-1)

        valid_mask = (targets > 0) & (targets != self.eos_token_id) & (targets != self.pad_token_id)
        n_valid = valid_mask.sum().item()

        if n_valid < 2:
            return torch.tensor(0.0, device=features.device, requires_grad=True)

        features = features[valid_mask]
        targets = targets[valid_mask]
        positions = positions[valid_mask]

        features = F.normalize(features, p=2, dim=-1)
        sim_matrix = torch.matmul(features, features.t()) / self.temperature
        sim_max, _ = sim_matrix.max(dim=1, keepdim=True)
        sim_matrix = sim_matrix - sim_max.detach()
        exp_sim = torch.exp(sim_matrix)

        positive_mask = targets.unsqueeze(0) == targets.unsqueeze(1)
        if self.position_aware:
            positive_mask = positive_mask & (positions.unsqueeze(0) == positions.unsqueeze(1))
            positive_mask = positive_mask & ~torch.eye(
                positive_mask.size(0), device=positive_mask.device, dtype=torch.bool)
            valid_anchor = positive_mask.any(dim=1)
            if valid_anchor.sum().item() == 0:
                return torch.tensor(0.0, device=features.device, requires_grad=True)
            numerator = (exp_sim * positive_mask.float()).sum(dim=1)
            denominator = exp_sim.sum(dim=1)
            loss = -torch.log(numerator[valid_anchor] / (denominator[valid_anchor] + 1e-8))
        else:
            numerator = (exp_sim * positive_mask.float()).sum(dim=1)
            denominator = exp_sim.sum(dim=1)
            loss = -torch.log(numerator / (denominator + 1e-8))

        return loss.mean()
