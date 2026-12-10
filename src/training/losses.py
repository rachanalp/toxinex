"""Masked binary cross-entropy loss handling NaN labels in multi-task toxicity data."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

Path("src/training").mkdir(parents=True, exist_ok=True)


class MaskedBCEWithLogitsLoss(nn.Module):
    """Computes BCEWithLogitsLoss strictly over non-NaN target entries."""

    def __init__(self, pos_weight: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute mean masked BCE loss where NaN targets receive validity weight 0.0."""
        if logits.shape != targets.shape:
            raise ValueError(
                f"logits shape {tuple(logits.shape)} must match targets shape {tuple(targets.shape)}"
            )

        valid_mask = ~torch.isnan(targets)
        safe_targets = torch.where(valid_mask, targets.float(), torch.zeros_like(targets, dtype=torch.float32))

        weight_tensor = self.pos_weight.to(device=logits.device) if self.pos_weight is not None else None
        per_entry_loss = F.binary_cross_entropy_with_logits(
            logits.float(),
            safe_targets,
            pos_weight=weight_tensor,
            reduction="none",
        )

        mask_float = valid_mask.to(dtype=per_entry_loss.dtype)
        valid_count = mask_float.sum()
        if valid_count.item() == 0.0:
            # Keep graph connected to logits if an entire batch is NaN.
            return (logits.sum() * 0.0)

        masked_loss = (per_entry_loss * mask_float).sum() / valid_count
        return masked_loss