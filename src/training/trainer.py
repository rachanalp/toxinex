"""Seeded PyG training loop with validation ROC-AUC early stopping and checkpointing."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from src.training.losses import MaskedBCEWithLogitsLoss

Path("src/training").mkdir(parents=True, exist_ok=True)

TARGET_NAMES: Tuple[str, str, str] = ("NR-AR", "SR-MMP", "SR-p53")


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    """Configuration for GNN training and validation early stopping."""

    model_name: str = "gine"
    split_name: str = "scaffold"
    in_channels: int = 44
    edge_dim: int = 10
    hidden_channels: int = 128
    num_layers: int = 3
    num_tasks: int = 3
    dropout: float = 0.2
    pooling: str = "mean_max"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 50
    patience: int = 10
    seed: int = 42
    checkpoint_dir: str = "checkpoints"


def _extract_targets(batch: Any, num_tasks: int) -> torch.Tensor:
    """Extract targets tensor of shape (batch_size, num_tasks) from a PyG Batch."""
    if not hasattr(batch, "y") or batch.y is None:
        raise ValueError("Batch is missing 'y' targets.")
    y = batch.y.float()
    if y.ndim == 1:
        if y.numel() % num_tasks != 0:
            raise ValueError(f"1D target tensor of length {y.numel()} not divisible by {num_tasks}")
        y = y.view(-1, num_tasks)
    elif y.ndim == 2 and y.size(1) != num_tasks:
        raise ValueError(f"Expected y with {num_tasks} columns, got {tuple(y.shape)}")
    return y


@torch.no_grad()
def predict_and_evaluate_roc_auc(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_tasks: int = 3,
) -> Dict[str, Any]:
    """Run evaluation on a DataLoader and compute masked loss plus per-target/mean ROC-AUC."""
    model.eval()
    total_loss = 0.0
    total_batches = 0

    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for batch in loader:
        batch = batch.to(device)
        targets = _extract_targets(batch, num_tasks=num_tasks)
        edge_attr = getattr(batch, "edge_attr", None)

        logits = model(batch.x.float(), batch.edge_index, edge_attr=edge_attr, batch=batch.batch)
        if logits.shape != targets.shape:
            raise ValueError(f"Logits shape {tuple(logits.shape)} != targets shape {tuple(targets.shape)}")

        loss = criterion(logits, targets)
        total_loss += float(loss.item())
        total_batches += 1

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(targets.cpu().numpy())

    mean_loss = total_loss / max(total_batches, 1)
    probs_arr = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, num_tasks), dtype=np.float32)
    targets_arr = (
        np.concatenate(all_targets, axis=0) if all_targets else np.full((0, num_tasks), np.nan, dtype=np.float32)
    )

    per_target_auc: Dict[str, Optional[float]] = {}
    valid_aucs: List[float] = []

    for idx in range(num_tasks):
        task_name = TARGET_NAMES[idx] if idx < len(TARGET_NAMES) else f"task_{idx}"
        y_true = targets_arr[:, idx]
        y_score = probs_arr[:, idx]
        mask = ~np.isnan(y_true)

        if mask.sum() < 2 or len(np.unique(y_true[mask])) < 2:
            per_target_auc[task_name] = None
        else:
            score = float(roc_auc_score(y_true[mask], y_score[mask]))
            per_target_auc[task_name] = score
            valid_aucs.append(score)

    mean_roc_auc = float(np.mean(valid_aucs)) if valid_aucs else 0.0
    return {
        "loss": mean_loss,
        "mean_roc_auc": mean_roc_auc,
        "per_target_roc_auc": per_target_auc,
        "probs": probs_arr,
        "targets": targets_arr,
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Train a GNN model with early stopping on validation ROC-AUC and save best checkpoint."""
    set_seed(config.seed)
    resolved_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(resolved_device)

    criterion = MaskedBCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    ckpt_dir = Path(config.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_tag = f"{config.model_name}_{config.split_name}_L{config.num_layers}_{config.pooling}_seed{config.seed}"
    best_ckpt_path = ckpt_dir / f"{run_tag}_best.pt"
    history_path = ckpt_dir / f"{run_tag}_history.json"

    best_val_auc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for batch in train_loader:
            batch = batch.to(resolved_device)
            targets = _extract_targets(batch, num_tasks=config.num_tasks)
            edge_attr = getattr(batch, "edge_attr", None)

            optimizer.zero_grad()
            logits = model(batch.x.float(), batch.edge_index, edge_attr=edge_attr, batch=batch.batch)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss_sum += float(loss.item())
            train_batches += 1

        train_loss = train_loss_sum / max(train_batches, 1)
        val_metrics = predict_and_evaluate_roc_auc(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=resolved_device,
            num_tasks=config.num_tasks,
        )
        val_auc = float(val_metrics["mean_roc_auc"])

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": float(val_metrics["loss"]),
            "val_mean_roc_auc": val_auc,
            "val_per_target_roc_auc": val_metrics["per_target_roc_auc"],
        }
        history.append(epoch_record)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "epoch": best_epoch,
                    "best_val_roc_auc": best_val_auc,
                    "model_state_dict": model.state_dict(),
                    "config": asdict(config),
                    "val_per_target_roc_auc": val_metrics["per_target_roc_auc"],
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.patience:
            break

    with history_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "config": asdict(config),
                "best_epoch": best_epoch,
                "best_val_roc_auc": best_val_auc,
                "checkpoint_path": str(best_ckpt_path),
                "history": history,
            },
            f,
            indent=2,
        )

    return {
        "best_epoch": best_epoch,
        "best_val_roc_auc": best_val_auc,
        "checkpoint_path": str(best_ckpt_path),
        "history_path": str(history_path),
        "history": history,
    }