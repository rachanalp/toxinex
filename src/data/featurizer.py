"""Deterministic RDKit molecular featurization for ToxiNex (44-dim node, 10-dim edge)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize
from torch_geometric.data import Data

NODE_DIM: int = 44
EDGE_DIM: int = 10

ATOM_SYMBOLS: list[str] = ["B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"]
ATOM_DEGREES: list[int] = [0, 1, 2, 3, 4]
FORMAL_CHARGES: list[int] = [-2, -1, 0, 1, 2]
HYBRIDIZATIONS: list[Chem.rdchem.HybridizationType] = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
HYDROGEN_COUNTS: list[int] = [0, 1, 2, 3]
RADICAL_ELECTRONS: list[int] = [0, 1]
CHIRAL_TAGS: list[Chem.rdchem.ChiralType] = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
]

BOND_TYPES: list[Chem.rdchem.BondType] = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
BOND_STEREOS: list[Chem.rdchem.BondStereo] = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
]

_LARGEST_FRAGMENT_CHOOSER = rdMolStandardize.LargestFragmentChooser()


def _one_hot(value: object, choices: list[object], include_other: bool = True) -> list[float]:
    """Encode value as a one-hot list, optionally appending an 'Other' bucket."""
    encoded = [1.0 if value == choice else 0.0 for choice in choices]
    if include_other:
        encoded.append(1.0 if value not in choices else 0.0)
    return encoded


def sanitize_smiles(
    smiles: str,
    keep_largest_fragment: bool = True,
) -> tuple[Optional[Chem.Mol], Optional[str], str]:
    """Parse and sanitize a SMILES string.

    Returns:
        Tuple of (sanitized_mol, canonical_smiles, status_reason).
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None, None, "empty_or_non_string_smiles"

    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None, None, "rdkit_parse_failure"

    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None, None, "rdkit_sanitize_failure"

    if keep_largest_fragment and "." in Chem.MolToSmiles(mol, canonical=True):
        try:
            mol = _LARGEST_FRAGMENT_CHOOSER.choose(mol)
            Chem.SanitizeMol(mol)
        except Exception:
            return None, None, "fragment_selection_failure"

    if mol is None or mol.GetNumAtoms() == 0:
        return None, None, "zero_atoms_after_processing"

    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return mol, canonical, "ok"


def get_atom_features(atom: Chem.Atom) -> list[float]:
    """Compute the 44-dimensional atom feature vector for a single RDKit Atom."""
    features: list[float] = []
    features.extend(_one_hot(atom.GetSymbol(), ATOM_SYMBOLS, include_other=True))          # 12
    features.extend(_one_hot(atom.GetTotalDegree(), ATOM_DEGREES, include_other=True))    # 6
    features.extend(_one_hot(atom.GetFormalCharge(), FORMAL_CHARGES, include_other=True))  # 6
    features.extend(_one_hot(atom.GetHybridization(), HYBRIDIZATIONS, include_other=True))# 6
    features.append(1.0 if atom.GetIsAromatic() else 0.0)                                # 1
    features.extend(_one_hot(atom.GetTotalNumHs(), HYDROGEN_COUNTS, include_other=True))  # 5
    features.extend(_one_hot(atom.GetNumRadicalElectrons(), RADICAL_ELECTRONS, True))     # 3
    features.append(1.0 if atom.IsInRing() else 0.0)                                    # 1
    features.extend(_one_hot(atom.GetChiralTag(), CHIRAL_TAGS, include_other=True))       # 4

    if len(features) != NODE_DIM:
        raise ValueError(f"Expected node feature length {NODE_DIM}, got {len(features)}")
    return features


def get_bond_features(bond: Chem.Bond) -> list[float]:
    """Compute the 10-dimensional bond feature vector for a single RDKit Bond."""
    features: list[float] = []
    features.extend(_one_hot(bond.GetBondType(), BOND_TYPES, include_other=False))       # 4
    features.append(1.0 if bond.GetIsConjugated() else 0.0)                               # 1
    features.append(1.0 if bond.IsInRing() else 0.0)                                      # 1
    features.extend(_one_hot(bond.GetStereo(), BOND_STEREOS, include_other=False))      # 4

    if len(features) != EDGE_DIM:
        raise ValueError(f"Expected edge feature length {EDGE_DIM}, got {len(features)}")
    return features


def mol_to_pyg_data(
    mol: Chem.Mol,
    canonical_smiles: str,
    targets: np.ndarray,
    mask: np.ndarray,
    scaffold_smiles: str = "",
) -> Data:
    """Convert a sanitized RDKit Mol into a PyTorch Geometric Data object."""
    num_atoms = mol.GetNumAtoms()
    x_list = [get_atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(x_list, dtype=torch.float32)

    edge_indices: list[list[int]] = []
    edge_attrs: list[list[float]] = []

    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        b_feat = get_bond_features(bond)
        edge_indices.append([u, v])
        edge_attrs.append(b_feat)
        edge_indices.append([v, u])
        edge_attrs.append(b_feat)

    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, EDGE_DIM), dtype=torch.float32)

    y_tensor = torch.tensor(targets, dtype=torch.float32).unsqueeze(0)
    mask_tensor = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

    if x.shape != (num_atoms, NODE_DIM):
        raise ValueError(f"Invalid node tensor shape {tuple(x.shape)} for {canonical_smiles}")
    if edge_attr.shape[1] != EDGE_DIM:
        raise ValueError(f"Invalid edge feature dim {edge_attr.shape[1]} for {canonical_smiles}")
    if torch.isnan(x).any() or torch.isnan(edge_attr).any() or torch.isnan(mask_tensor).any():
        raise ValueError(f"Unexpected NaN in features or mask for {canonical_smiles}")

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y_tensor,
        mask=mask_tensor,
        smiles=canonical_smiles,
        scaffold=scaffold_smiles,
    )


def compute_morgan_fingerprint(
    smiles: str,
    radius: int = 2,
    n_bits: int = 2048,
) -> Optional[np.ndarray]:
    """Compute a binary Morgan/ECFP fingerprint array of shape (n_bits,)."""
    mol, _, status = sanitize_smiles(smiles, keep_largest_fragment=True)
    if mol is None or status != "ok":
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def ensure_processed_dir(path: str | Path) -> Path:
    """Ensure parent directory exists and return Path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p