"""GINEConv primary model using 44-dim node features and 10-dim edge attributes."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

from src.models.gcn import _pool_graph

Path("src/models").mkdir(parents=True, exist_ok=True)


class ToxGINE(nn.Module):
    """Multi-task GINE model with Concat[GlobalMeanPool, GlobalMaxPool] and 3 output logits."""

    def __init__(
        self,
        in_channels: int = 44,
        edge_dim: int = 10,
        hidden_channels: int = 128,
        num_layers: int = 3,
        num_tasks: int = 3,
        dropout: float = 0.2,
        pooling: str = "mean_max",
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if edge_dim <= 0:
            raise ValueError(f"edge_dim must be positive, got {edge_dim}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if num_tasks < 1:
            raise ValueError(f"num_tasks must be >= 1, got {num_tasks}")

        self.in_channels = in_channels
        self.edge_dim = edge_dim
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.num_tasks = num_tasks
        self.dropout = dropout
        self.pooling = pooling

        self.node_in_proj = nn.Linear(in_channels, hidden_channels)
        self.edge_proj = nn.Linear(edge_dim, hidden_channels)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
            )
            self.convs.append(GINEConv(nn=mlp, edge_dim=hidden_channels))
            self.norms.append(nn.BatchNorm1d(hidden_channels))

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
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass using node features (44), edge_attr (10), and pooled graph features."""
        if x.ndim != 2 or x.size(1) != self.in_channels:
            raise ValueError(f"Expected x with shape (N, {self.in_channels}), got {tuple(x.shape)}")
        if edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError(f"Expected edge_index with shape (2, E), got {tuple(edge_index.shape)}")
        if edge_attr is None:
            raise ValueError("ToxGINE requires edge_attr (10-dim bond features), got None.")
        if edge_attr.ndim != 2 or edge_attr.size(1) != self.edge_dim:
            raise ValueError(
                f"Expected edge_attr with shape (E, {self.edge_dim}), got {tuple(edge_attr.shape)}"
            )

        h = F.relu(self.node_in_proj(x))
        edge_emb = F.relu(self.edge_proj(edge_attr.float()))

        for conv, norm in zip(self.convs, self.norms):
            h = conv(h, edge_index, edge_emb)
            if h.size(0) > 1:
                h = norm(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        graph_emb = _pool_graph(h, batch=batch, pooling=self.pooling)
        logits = self.head(graph_emb)
        return logits