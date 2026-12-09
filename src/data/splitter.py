"""Deterministic Bemis-Murcko scaffold and random 80/10/10 split generator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def compute_bemis_murcko_scaffold(smiles: str) -> str:
    """Return canonical Bemis-Murcko generic/core scaffold SMILES for a molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold_mol is None or scaffold_mol.GetNumAtoms() == 0:
        return ""
    return Chem.MolToSmiles(scaffold_mol, canonical=True)


def generate_frozen_splits(
    smiles_list: list[str],
    scaffold_out_path: str | Path = "data/splits/splits_scaffold.json",
    random_out_path: str | Path = "data/splits/splits_random.json",
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Generate deterministic 80/10/10 scaffold and random index splits and save JSON."""
    if not smiles_list:
        raise ValueError("Cannot split an empty list of molecules.")
    if train_ratio + val_ratio >= 1.0 or train_ratio <= 0.0 or val_ratio <= 0.0:
        raise ValueError("Invalid split ratios; test_ratio = 1 - train_ratio - val_ratio must be > 0.")

    n_total = len(smiles_list)
    n_train_target = int(round(n_total * train_ratio))
    n_val_target = int(round(n_total * val_ratio))

    rng = np.random.default_rng(seed)

    perm = rng.permutation(n_total).tolist()
    random_splits: dict[str, list[int]] = {
        "train": sorted(perm[:n_train_target]),
        "val": sorted(perm[n_train_target : n_train_target + n_val_target]),
        "test": sorted(perm[n_train_target + n_val_target :]),
    }

    scaffold_to_indices: dict[str, list[int]] = {}
    for idx, smi in enumerate(smiles_list):
        scaf = compute_bemis_murcko_scaffold(smi)
        scaffold_to_indices.setdefault(scaf, []).append(idx)

    sorted_groups = sorted(
        scaffold_to_indices.items(),
        key=lambda item: (-len(item[1]), item[0]),
    )
    groups_only = [indices for _, indices in sorted_groups]
    rng.shuffle(groups_only)

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for group in groups_only:
        if len(train_idx) + len(group) <= n_train_target:
            train_idx.extend(group)
        elif len(val_idx) + len(group) <= n_val_target:
            val_idx.extend(group)
        else:
            test_idx.extend(group)

    scaffold_splits: dict[str, list[int]] = {
        "train": sorted(train_idx),
        "val": sorted(val_idx),
        "test": sorted(test_idx),
    }

    _validate_splits(scaffold_splits, n_total, name="scaffold")
    _validate_splits(random_splits, n_total, name="random")

    scaf_path = Path(scaffold_out_path)
    rand_path = Path(random_out_path)
    scaf_path.parent.mkdir(parents=True, exist_ok=True)
    rand_path.parent.parent.mkdir(parents=True, exist_ok=True) if False else rand_path.parent.mkdir(parents=True, exist_ok=True)

    with scaf_path.open("w", encoding="utf-8") as f:
        json.dump(scaffold_splits, f, indent=2)

    with rand_path.open("w", encoding="utf-8") as f:
        json.dump(random_splits, f, indent=2)

    return scaffold_splits, random_splits


def _validate_splits(splits: dict[str, list[int]], n_total: int, name: str) -> None:
    """Verify disjointness, bounds, and full coverage of all dataset indices."""
    train_set = set(splits["train"])
    val_set = set(splits["val"])
    test_set = set(splits["test"])

    if len(train_set) != len(splits["train"]):
        raise ValueError(f"Duplicate indices inside {name} train split.")
    if len(val_set) != len(splits["val"]):
        raise ValueError(f"Duplicate indices inside {name} val split.")
    if len(test_set) != len(splits["test"]):
        raise ValueError(f"Duplicate indices inside {name} test split.")

    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise ValueError(f"Data leakage detected: overlapping indices across {name} splits.")

    union_all = train_set | val_set | test_set
    expected_all = set(range(n_total))
    if union_all != expected_all:
        raise ValueError(
            f"{name} split coverage mismatch: got {len(union_all)} unique indices, expected {n_total}."
        )