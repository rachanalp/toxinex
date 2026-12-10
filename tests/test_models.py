"""Unit tests for ToxGCN and ToxGINE architectures and contracts."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch, Data

from src.models.gcn import ToxGCN
from src.models.gine import ToxGINE

Path("tests").mkdir(parents=True, exist_ok=True)


def _make_sample_batch() -> Batch:
    """Create a 2-graph batch with 44-dim node features and 10-dim edge features."""
    torch.manual_seed(42)
    g1 = Data(
        x=torch.randn(5, 44),
        edge_index=torch.tensor([[0, 1, 2, 3, 1, 2], [1, 0, 1, 2, 2, 3]], dtype=torch.long),
        edge_attr=torch.randn(6, 10),
        y=torch.tensor([[1.0, 0.0, float("nan")]]),
    )
    g2 = Data(
        x=torch.randn(4, 44),
        edge_index=torch.tensor([[0, 1, 2, 1], [1, 2, 3, 0]], dtype=torch.long),
        edge_attr=torch.randn(4, 10),
        y=torch.tensor([[0.0, 1.0, 0.0]]),
    )
    return Batch.from_data_list([g1, g2])


def test_gcn_forward_shape_and_ignores_edge_attr() -> None:
    """Verify ToxGCN outputs (B, 3) and produces identical logits regardless of edge_attr."""
    batch = _make_sample_batch()
    model = ToxGCN(in_channels=44, hidden_channels=64, num_layers=3, num_tasks=3, pooling="mean_max")
    model.eval()

    out_a = model(batch.x, batch.edge_index, batch=batch.batch, edge_attr=batch.edge_attr)
    out_b = model(batch.x, batch.edge_index, batch=batch.batch, edge_attr=torch.zeros_like(batch.edge_attr))

    assert out_a.shape == (2, 3)
    assert torch.allclose(out_a, out_b, atol=1e-6)


def test_gine_forward_shape_and_requires_edge_attr() -> None:
    """Verify ToxGINE outputs (B, 3) with edge_attr and raises when edge_attr is missing."""
    batch = _make_sample_batch()
    model = ToxGINE(
        in_channels=44,
        edge_dim=10,
        hidden_channels=64,
        num_layers=3,
        num_tasks=3,
        pooling="mean_max",
    )
    model.eval()

    out = model(batch.x, batch.edge_index, edge_attr=batch.edge_attr, batch=batch.batch)
    assert out.shape == (2, 3)
    assert torch.all(torch.isfinite(out))

    with pytest.raises(ValueError, match="edge_attr"):
        model(batch.x, batch.edge_index, edge_attr=None, batch=batch.batch)