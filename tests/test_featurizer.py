"""Unit tests for Member 1 featurization, missing-label masking, and deterministic splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.featurizer import (
    EDGE_DIM,
    NODE_DIM,
    compute_morgan_fingerprint,
    mol_to_pyg_data,
    sanitize_smiles,
)
from src.data.splitter import generate_frozen_splits


def test_valid_smiles_graph_shapes_and_types() -> None:
    mol, canon, status = sanitize_smiles("CC(=O)Oc1ccccc1C(=O)O", keep_largest_fragment=True)
    assert status == "ok"
    assert mol is not None
    assert canon is not None

    y = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    mask = np.array([1.0, 1.0, 0.0], dtype=np.float32)
    data = mol_to_pyg_data(mol=mol, canonical_smiles=canon, targets=y, mask=mask, scaffold_smiles="c1ccccc1")

    assert data.x.ndim == 2
    assert data.x.shape[0] == mol.GetNumAtoms()
    assert data.x.shape[1] == NODE_DIM == 44

    assert data.edge_index.ndim == 2
    assert data.edge_index.shape[0] == 2
    assert data.edge_attr.ndim == 2
    assert data.edge_attr.shape == (data.edge_index.shape[1], EDGE_DIM)
    assert EDGE_DIM == 10

    assert data.y.shape == (1, 3)
    assert data.mask.shape == (1, 3)
    assert data.mask[0, 2].item() == 0.0


def test_invalid_smiles_rejected_cleanly() -> None:
    mol, canon, status = sanitize_smiles("INVALID_SMILES_XYZ_123", keep_largest_fragment=True)
    assert mol is None
    assert canon is None
    assert status != "ok"


def test_morgan_fingerprint_length_and_values() -> None:
    fp = compute_morgan_fingerprint("c1ccncc1", radius=2, n_bits=2048)
    assert fp is not None
    assert fp.shape == (2048,)
    assert set(np.unique(fp)).issubset({0.0, 1.0})


def test_frozen_splits_disjoint_and_reproducible(tmp_path: Path) -> None:
    smiles = [
        "c1ccccc1",
        "c1ccc(O)cc1",
        "c1ccc(N)cc1",
        "CC(=O)Nc1ccccc1",
        "CCN(CC)CC",
        "O=C(O)CCC(=O)O",
        "c1ccncc1",
        "CC(C)(C)c1ccc(O)cc1",
        "COc1ccc(C=O)cc1",
        "Clc1ccc(Cl)c(Cl)c1",
        "Cc1cccc(C)c1",
        "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    ]
    scaf_a, rand_a = generate_frozen_splits(
        smiles_list=smiles,
        scaffold_out_path=tmp_path / "a_scaf.json",
        random_out_path=tmp_path / "a_rand.json",
        seed=42,
    )
    scaf_b, rand_b = generate_frozen_splits(
        smiles_list=smiles,
        scaffold_out_path=tmp_path / "b_scaf.json",
        random_out_path=tmp_path / "b_rand.json",
        seed=42,
    )

    assert scaf_a == scaf_b
    assert rand_a == rand_b

    for split_dict in (scaf_a, rand_a):
        tr, va, te = set(split_dict["train"]), set(split_dict["val"]), set(split_dict["test"])
        assert not (tr & va)
        assert not (tr & te)
        assert not (va & te)
        assert (tr | va | te) == set(range(len(smiles)))