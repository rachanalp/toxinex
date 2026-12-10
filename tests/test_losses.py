"""Unit tests for MaskedBCEWithLogitsLoss handling NaN labels."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.training.losses import MaskedBCEWithLogitsLoss

Path("tests").mkdir(parents=True, exist_ok=True)


def test_masked_bce_ignores_nan_targets() -> None:
    """Verify NaN entries do not affect loss value or gradients."""
    torch.manual_seed(42)
    criterion = MaskedBCEWithLogitsLoss()

    logits_clean = torch.tensor([[1.2, -0.5, 0.3], [-1.0, 0.8, -0.2]], requires_grad=True)
    targets_clean = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    loss_clean = criterion(logits_clean, targets_clean)

    logits_masked = logits_clean.detach().clone().requires_grad_(True)
    targets_masked = torch.tensor([[1.0, float("nan"), 1.0], [0.0, 1.0, float("nan")]])
    loss_masked = criterion(logits_masked, targets_masked)

    expected_unmasked_subset = torch.nn.functional.binary_cross_entropy_with_logits(
        logits_clean.detach(),
        targets_clean,
        reduction="none",
    )
    keep = torch.tensor([[True, False, True], [True, True, False]])
    expected_loss = expected_unmasked_subset[keep].mean()

    assert torch.isfinite(loss_masked)
    assert torch.allclose(loss_masked, expected_loss, atol=1e-6)
    assert not torch.allclose(loss_masked, loss_clean, atol=1e-5)

    loss_masked.backward()
    assert logits_masked.grad is not None
    assert torch.all(torch.isfinite(logits_masked.grad))


def test_masked_bce_all_nan_returns_zero() -> None:
    """Verify all-NaN targets return zero loss safely without NaN output."""
    criterion = MaskedBCEWithLogitsLoss()
    logits = torch.tensor([[0.5, -0.2, 0.1]], requires_grad=True)
    targets = torch.full((1, 3), float("nan"))

    loss = criterion(logits, targets)
    assert loss.item() == pytest.approx(0.0)
    assert not torch.isnan(loss)