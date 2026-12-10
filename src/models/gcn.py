"""GCNConv baseline model using node features and graph topology only."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_max_pool, global_mean_pool

Path("src/models").mkdir(parents=True, exist_ok=True)


def _pool_graph(x: torch.Tensor, batch: Optional[torch.Tensor], pooling: str) -> torch.Tensor:
    """Pool node embeddings into graph-level embeddings."""
    if batch is None:
        batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

    mode = pooling.lower()
    if mode == "mean_max":
        return torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=-1)
    if mode == "mean":
        return global_mean_pool(x, batch)
    if mode == "max":
        return global_max_pool(x, batch)
    raise ValueError(f"Unsupported pooling mode '{pooling}'. Choose from: mean_max, mean, max.")


class ToxGCN(nn.Module):
    """Multi-task GCN baseline that intentionally omits edge attributes."""

    def __init__(
        self,
        in_channels: int = 44,
        hidden_channels: int = 128,
        num_layers: int = 3,
        num_tasks: int = 3,
        dropout: float = 0.2,
        pooling: str = "mean_max",
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if num_tasks < 1:
            raise ValueError(f"num_tasks must be >= 1, got {num_tasks}")

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.num_tasks = num_tasks
        self.dropout = dropout
        self.pooling = pooling

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        current_dim = in_channels
        for _ in range(num_layers):
            self.convs.append(GCNConv(current_dim, hidden_channels))
            self.norms.append(nn.BatchNorm1d(hidden_channels))
            current_dim = hidden_channels

        pooled_dim = hidden_channels * 2 if pooling.lower() == "mean_max" else hidden_channels
        self.head = nn.Sequential(
            nn.Linear(pooled_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, num_tasks),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass using x and edge_index only; edge_attr is intentionally ignored."""
        del edge_attr  # Contract: GCNConv baseline omits edge_attr.

        if x.ndim != 2 or x.size(1) != self.in_channels:
            raise ValueError(f"Expected x with shape (N, {self.in_channels}), got {tuple(x.shape)}")
        if edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError(f"Expected edge_index with shape (2, E), got {tuple(edge_index.shape)}")

        h = x
        for conv, norm in zip(self.convs, self.norms):
            h = conv(h, edge_index)
            if h.size(0) > 1:
                h = norm(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        graph_emb = _pool_graph(h, batch=batch, pooling=self.pooling)
        logits = self.head(graph_emb)
        return logits