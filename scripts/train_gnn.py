"""CLI & Colab entry point for training GCN/GINE models and running depth/pooling ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from src.models.gcn import ToxGCN
from src.models.gine import ToxGINE
from src.training.trainer import TrainConfig, predict_and_evaluate_roc_auc, set_seed, train_model
from src.training.losses import MaskedBCEWithLogitsLoss

Path("scripts").mkdir(parents=True, exist_ok=True)


def _load_split_indices(split_path: Path) -> Dict[str, List[int]]:
    """Load frozen train/val/test indices from JSON."""
    if not split_path.exists():
        raise FileNotFoundError(
            f"Frozen split file not found at '{split_path}'. Ensure Member 1 generated it first."
        )
    with split_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    required_keys = ("train", "val", "test")
    for key in required_keys:
        if key not in data or not isinstance(data[key], list):
            raise ValueError(f"Split JSON '{split_path}' missing valid '{key}' index list.")
    return {k: [int(i) for i in data[k]] for k in required_keys}


def _load_graphs(graphs_path: Path) -> List[Data]:
    """Load processed PyTorch Geometric graph objects."""
    if not graphs_path.exists():
        raise FileNotFoundError(
            f"Processed graph file not found at '{graphs_path}'. Ensure Member 1 generated it first."
        )
    loaded: Any = torch.load(graphs_path, map_location="cpu", weights_only=False)
    if isinstance(loaded, list):
        graphs = loaded
    elif isinstance(loaded, dict) and "graphs" in loaded:
        graphs = loaded["graphs"]
    else:
        raise ValueError(f"Unexpected format in '{graphs_path}': {type(loaded)}")

    if len(graphs) == 0:
        raise ValueError(f"No graphs found in '{graphs_path}'.")
    return graphs


def _subset_graphs(graphs: List[Data], indices: List[int]) -> List[Data]:
    """Select graphs by frozen index list with bounds verification."""
    n_total = len(graphs)
    subset: List[Data] = []
    for idx in indices:
        if idx < 0 or idx >= n_total:
            raise IndexError(f"Split index {idx} out of bounds for dataset of size {n_total}")
        subset.append(graphs[idx])
    return subset


def _build_model(config: TrainConfig) -> torch.nn.Module:
    """Instantiate ToxGCN or ToxGINE according to TrainConfig."""
    name = config.model_name.lower()
    if name == "gcn":
        return ToxGCN(
            in_channels=config.in_channels,
            hidden_channels=config.hidden_channels,
            num_layers=config.num_layers,
            num_tasks=config.num_tasks,
            dropout=config.dropout,
            pooling=config.pooling,
        )
    if name == "gine":
        return ToxGINE(
            in_channels=config.in_channels,
            edge_dim=config.edge_dim,
            hidden_channels=config.hidden_channels,
            num_layers=config.num_layers,
            num_tasks=config.num_tasks,
            dropout=config.dropout,
            pooling=config.pooling,
        )
    raise ValueError(f"Unsupported model '{config.model_name}'. Choose 'gcn' or 'gine'.")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for GNN training and ablations."""
    parser = argparse.ArgumentParser(description="Train ToxiNex GNN models (GCN / GINE).")
    parser.add_argument("--model", type=str, default="gine", choices=["gcn", "gine"])
    parser.add_argument("--split", type=str, default="scaffold", choices=["scaffold", "random"])
    parser.add_argument("--graphs-path", type=str, default="data/processed/tox21_pyg_graphs.pt")
    parser.add_argument("--splits-dir", type=str, default="data/splits")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--hidden-channels", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--pooling", type=str, default="mean_max", choices=["mean_max", "mean", "max"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """Execute training run and log best validation ROC-AUC."""
    args = parse_args()
    set_seed(args.seed)

    split_file = Path(args.splits_dir) / f"splits_{args.split}.json"
    graphs = _load_graphs(Path(args.graphs_path))
    splits = _load_split_indices(split_file)

    train_graphs = _subset_graphs(graphs, splits["train"])
    val_graphs = _subset_graphs(graphs, splits["val"])
    test_graphs = _subset_graphs(graphs, splits["test"])

    sample_x_dim = int(train_graphs[0].x.size(1))
    sample_edge_dim = int(train_graphs[0].edge_attr.size(1)) if getattr(train_graphs[0], "edge_attr", None) is not None else 10
    num_tasks = 3

    config = TrainConfig(
        model_name=args.model,
        split_name=args.split,
        in_channels=sample_x_dim,
        edge_dim=sample_edge_dim,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        num_tasks=num_tasks,
        dropout=args.dropout,
        pooling=args.pooling,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
    )

    train_loader = DataLoader(train_graphs, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=config.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(config)

    summary = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
    )

    ckpt_payload = torch.load(summary["checkpoint_path"], map_location=device, weights_only=False)
    model.load_state_dict(ckpt_payload["model_state_dict"])
    val_eval = predict_and_evaluate_roc_auc(model, val_loader, MaskedBCEWithLogitsLoss(), device, num_tasks=num_tasks)

    print(f"Model: {config.model_name.upper()} | Split: {config.split_name} | Layers: {config.num_layers} | Pooling: {config.pooling}")
    print(f"Best Epoch: {summary['best_epoch']} | Best Val ROC-AUC: {val_eval['mean_roc_auc']:.4f}")
    print(f"Per-target Val ROC-AUC: {val_eval['per_target_roc_auc']}")
    print(f"Checkpoint saved: {summary['checkpoint_path']} (test graphs available: {len(test_graphs)})")


if __name__ == "__main__":
    main()