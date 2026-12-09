"""Build and freeze ToxiNex PyTorch Geometric graph dataset and split files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.featurizer import (
    mol_to_pyg_data,
    sanitize_smiles,
)
from src.data.splitter import compute_bemis_murcko_scaffold, generate_frozen_splits


def load_config(config_path: str | Path = "configs/default_config.yaml") -> dict[str, Any]:
    """Load YAML configuration dictionary."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def download_or_load_tox21_df(raw_csv_path: str | Path, url: str) -> pd.DataFrame:
    """Load Tox21 DataFrame from local disk or download once to raw_csv_path."""
    csv_path = Path(raw_csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        print(f"Downloading Tox21 dataset from {url} -> {csv_path}")
        urlretrieve(url, str(csv_path))
    return pd.read_csv(csv_path, compression="gzip")


def build_and_freeze_dataset(config_path: str | Path = "configs/default_config.yaml") -> dict[str, Any]:
    """Sanitize Tox21 molecules, build PyG graphs for locked targets, and freeze splits."""
    cfg = load_config(config_path)
    seed: int = int(cfg["project"]["seed"])
    targets: list[str] = list(cfg["project"]["targets"])
    if targets != ["NR-AR", "SR-MMP", "SR-p53"]:
        raise ValueError(f"Core ToxiNex scope requires ['NR-AR', 'SR-MMP', 'SR-p53'], got {targets}")

    np.random.seed(seed)
    torch.manual_seed(seed)

    df = download_or_load_tox21_df(
        raw_csv_path=cfg["data"]["raw_csv_path"],
        url=cfg["data"]["tox21_url"],
    )

    if "smiles" not in df.columns:
        raise KeyError("Expected 'smiles' column in Tox21 dataset.")
    for col in targets:
        if col not in df.columns:
            raise KeyError(f"Expected target column '{col}' in Tox21 dataset.")

    raw_count = len(df)
    keep_largest = bool(cfg["data"]["keep_largest_fragment"])
    dedup_canonical = bool(cfg["data"]["deduplicate_canonical_smiles"])

    rejection_counts: dict[str, int] = {}
    seen_smiles: set[str] = set()
    duplicate_count = 0

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        mol, canon_smi, status = sanitize_smiles(row["smiles"], keep_largest_fragment=keep_largest)
        if mol is None or canon_smi is None or status != "ok":
            rejection_counts[status] = rejection_counts.get(status, 0) + 1
            continue

        if dedup_canonical and canon_smi in seen_smiles:
            duplicate_count += 1
            continue
        seen_smiles.add(canon_smi)

        raw_vals = [row[t] for t in targets]
        y_arr = np.zeros((len(targets),), dtype=np.float32)
        mask_arr = np.zeros((len(targets),), dtype=np.float32)

        for idx, val in enumerate(raw_vals):
            if pd.notna(val):
                y_arr[idx] = float(val)
                mask_arr[idx] = 1.0

        scaffold_smi = compute_bemis_murcko_scaffold(canon_smi)
        graph_data = mol_to_pyg_data(
            mol=mol,
            canonical_smiles=canon_smi,
            targets=y_arr,
            mask=mask_arr,
            scaffold_smiles=scaffold_smi,
        )
        records.append({"smiles": canon_smi, "graph": graph_data, "y": y_arr, "mask": mask_arr})

    if not records:
        raise RuntimeError("No valid molecules remained after SMILES sanitization.")

    smiles_list = [rec["smiles"] for rec in records]
    pyg_graphs = [rec["graph"] for rec in records]
    y_matrix = np.stack([rec["y"] for rec in records], axis=0)
    mask_matrix = np.stack([rec["mask"] for rec in records], axis=0)

    scaffold_splits, random_splits = generate_frozen_splits(
        smiles_list=smiles_list,
        scaffold_out_path=cfg["data"]["scaffold_split_path"],
        random_out_path=cfg["data"]["random_split_path"],
        train_ratio=float(cfg["data"]["split_ratios"]["train"]),
        val_ratio=float(cfg["data"]["split_ratios"]["val"]),
        seed=seed,
    )

    graphs_out = Path(cfg["data"]["processed_graphs_path"])
    graphs_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pyg_graphs, graphs_out)

    target_stats: dict[str, dict[str, float | int]] = {}
    for t_idx, t_name in enumerate(targets):
        valid_mask = mask_matrix[:, t_idx] > 0.5
        valid_labels = y_matrix[valid_mask, t_idx]
        n_valid = int(valid_mask.sum())
        n_pos = int((valid_labels == 1.0).sum())
        n_neg = int((valid_labels == 0.0).sum())
        n_missing = int(len(records) - n_valid)
        target_stats[t_name] = {
            "valid_count": n_valid,
            "missing_count": n_missing,
            "positive_count": n_pos,
            "negative_count": n_neg,
            "positive_rate_among_valid": round(n_pos / max(n_valid, 1), 4),
        }

    summary: dict[str, Any] = {
        "project": cfg["project"]["name"],
        "seed": seed,
        "targets": targets,
        "raw_row_count": raw_count,
        "invalid_or_rejected_count": int(sum(rejection_counts.values())),
        "rejection_breakdown": rejection_counts,
        "duplicate_canonical_smiles_removed": duplicate_count,
        "final_molecule_count": len(records),
        "node_feature_dim": int(pyg_graphs[0].x.shape[1]),
        "edge_feature_dim": int(pyg_graphs[0].edge_attr.shape[1]),
        "split_sizes": {
            "scaffold": {k: len(v) for k, v in scaffold_splits.items()},
            "random": {k: len(v) for k, v in random_splits.items()},
        },
        "target_label_statistics": target_stats,
    }

    summary_out = Path(cfg["data"]["summary_json_path"])
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    with summary_out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved {len(pyg_graphs)} PyG graphs -> {graphs_out}")
    print(f"Saved dataset summary -> {summary_out}")
    print(
        "Frozen scaffold counts (train/val/test): "
        f"{len(scaffold_splits['train'])}/{len(scaffold_splits['val'])}/{len(scaffold_splits['test'])}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and freeze ToxiNex dataset & splits.")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    args = parser.parse_args()
    build_and_freeze_dataset(config_path=args.config)


if __name__ == "__main__":
    main()