"""GNNExplainer wrapper and RDKit molecular substructure visualization for ToxiNex."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import random

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from torch_geometric.data import Data
from torch_geometric.explain import Explainer, GNNExplainer

from src.training.metrics import TARGET_NAMES

TOXICOPHORE_SMARTS: Dict[str, str] = {
    "Aromatic nitro group": "[NX3](=[O])[O-]",
    "Aniline / aromatic amine": "[NX3;H2,H1;!$(NC=O)]c1ccccc1",
    "Michael acceptor (enone)": "[CX3]=[CX3][CX3]=[OX1]",
    "Polycyclic aromatic core": "c1ccc2c(c1)ccc1ccccc12",
    "Alkyl / aryl halide": "[CX4,c][F,Cl,Br,I]",
}


@dataclass
class ExplanationResult:
    """Container for node/edge attributions, RDKit image bytes, and toxicophore alignment notes."""

    smiles: str
    target_name: str
    target_index: int
    predicted_prob: float
    node_importance: np.ndarray
    edge_importance: np.ndarray
    matched_toxicophores: List[str]
    alignment_note: str
    svg_or_png_bytes: bytes


class _SingleTargetGraphWrapper(nn.Module):
    """Wraps a 3-logit graph model to expose a scalar logit for a single target task."""

    def __init__(self, base_model: nn.Module, target_index: int) -> None:
        super().__init__()
        self.base_model = base_model
        self.target_index = target_index

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        # Try passing edge_attr for GINE-style models; fall back for GCN-style models.
        try:
            logits = self.base_model(x, edge_index, edge_attr, batch)
        except TypeError:
            logits = self.base_model(x, edge_index, batch)
        if logits.ndim == 2:
            return logits[:, self.target_index]
        return logits


def set_seed(seed: int = 42) -> None:
    """Set seeds for deterministic explanation runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_toxicophores(smiles: str) -> List[str]:
    """Detect known structural alert motifs in a SMILES string using RDKit SMARTS."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    matched: List[str] = []
    for label, smarts in TOXICOPHORE_SMARTS.items():
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is not None and mol.HasSubstructMatch(pattern):
            matched.append(label)
    return matched


def _assess_alignment(
    smiles: str,
    top_atom_indices: List[int],
    matched_toxicophores: List[str],
) -> str:
    """Produce an honest note comparing high-attribution atoms against RDKit toxicophore matches."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "Unaligned / unverified: SMILES could not be parsed for structural alert comparison."

    alert_atom_set = set()
    for smarts in TOXICOPHORE_SMARTS.values():
        pat = Chem.MolFromSmarts(smarts)
        if pat is not None:
            for match in mol.GetSubstructMatches(pat):
                alert_atom_set.update(match)

    top_set = set(top_atom_indices)
    overlap = top_set.intersection(alert_atom_set)

    if matched_toxicophores and overlap:
        return (
            f"Partially aligned: Top GNNExplainer atoms overlap with known structural alert atoms "
            f"({', '.join(matched_toxicophores)}). Treat as hypothesis support rather than proof of causality."
        )
    if matched_toxicophores and not overlap:
        return (
            f"Non-aligned attribution: RDKit matched {', '.join(matched_toxicophores)}, "
            f"but the highest-weighted GNNExplainer atoms lie outside those motifs—highlighting a potential "
            f"blind spot or alternative graph signal used by the model."
        )
    return (
        "No preset SMARTS toxicophore matched: High-weight atoms reflect graph patterns favored by the "
        "model's decision boundary and require domain chemist review rather than assuming a known alert."
    )


def render_molecule_attribution_png(
    smiles: str,
    node_importance: np.ndarray,
    edge_index: np.ndarray,
    edge_importance: np.ndarray,
    top_k_atoms: int = 5,
    width: int = 640,
    height: int = 440,
) -> Tuple[bytes, List[int]]:
    """Render 2D RDKit molecule with top GNNExplainer atoms and bonds highlighted."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string passed to renderer: {smiles!r}")

    rdMolDescriptors.CalcMolFormula(mol)
    AllChem.Compute2DCoords(mol)

    num_atoms = mol.GetNumAtoms()
    if node_importance.shape[0] != num_atoms:
        raise ValueError(
            f"Atom count mismatch: RDKit molecule has {num_atoms} atoms, "
            f"but node_importance has length {node_importance.shape[0]}."
        )

    order = np.argsort(node_importance)[::-1]
    top_atoms = [int(idx) for idx in order[: min(top_k_atoms, num_atoms)] if node_importance[idx] > 0.0]

    atom_colors: Dict[int, Tuple[float, float, float, float]] = {}
    for rank, atom_idx in enumerate(top_atoms):
        intensity = max(0.25, 1.0 - 0.12 * rank)
        atom_colors[atom_idx] = (0.95, 0.35, 0.25, min(1.0, intensity))

    bond_indices: List[int] = []
    bond_colors: Dict[int, Tuple[float, float, float, float]] = {}
    if edge_index.size > 0 and edge_importance.size > 0:
        edge_order = np.argsort(edge_importance)[::-1]
        for e_idx in edge_order:
            u = int(edge_index[0, e_idx])
            v = int(edge_index[1, e_idx])
            if u < num_atoms and v < num_atoms:
                bond = mol.GetBondBetweenAtoms(u, v)
                if bond is not None:
                    b_idx = bond.GetIdx()
                    if b_idx not in bond_colors and len(bond_indices) < top_k_atoms:
                        bond_indices.append(b_idx)
                        bond_colors[b_idx] = (0.98, 0.65, 0.15, 0.75)

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.addAtomIndices = True
    drawer.DrawMolecule(
        mol,
        highlightAtoms=top_atoms,
        highlightAtomColors=atom_colors,
        highlightBonds=bond_indices,
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText(), top_atoms


def explain_molecule_prediction(
    model: nn.Module,
    data: Data,
    smiles: str,
    target_name: str = "NR-AR",
    epochs: int = 120,
    top_k_atoms: int = 5,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> ExplanationResult:
    """Run GNNExplainer on a single PyG molecular graph for one of the 3 Tox21 targets."""
    if target_name not in TARGET_NAMES:
        raise ValueError(f"Unsupported target {target_name!r}; expected one of {TARGET_NAMES}")

    set_seed(seed)
    run_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_idx = TARGET_NAMES.index(target_name)

    model = model.to(run_device)
    model.eval()

    x = data.x.to(run_device)
    edge_index = data.edge_index.to(run_device)
    edge_attr = data.edge_attr.to(run_device) if getattr(data, "edge_attr", None) is not None else None

    if not torch.isfinite(x).all():
        raise ValueError("Graph node features contain non-finite values.")
    if edge_attr is not None and not torch.isfinite(edge_attr).all():
        raise ValueError("Graph edge features contain non-finite values.")

    wrapped_model = _SingleTargetGraphWrapper(model, target_idx).to(run_device)
    wrapped_model.eval()

    with torch.no_grad():
        scalar_logit = wrapped_model(x, edge_index, edge_attr)
        pred_prob = float(torch.sigmoid(scalar_logit.reshape(-1)[0]).item())

    explainer = Explainer(
        model=wrapped_model,
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="binary_classification",
            task_level="graph",
            return_type="raw",
        ),
    )

    edge_attr_arg = edge_attr if edge_attr is not None else None
    explanation = explainer(x=x, edge_index=edge_index, edge_attr=edge_attr_arg)

    if explanation.node_mask is None:
        raise RuntimeError("GNNExplainer returned None for node_mask.")
    node_mask_np = explanation.node_mask.detach().cpu().numpy()
    node_importance = (
        np.linalg.norm(node_mask_np, axis=1) if node_mask_np.ndim > 1 else node_mask_np.reshape(-1)
    )

    if explanation.edge_mask is not None:
        edge_importance = explanation.edge_mask.detach().cpu().numpy().reshape(-1)
    else:
        edge_importance = np.zeros(edge_index.shape[1], dtype=np.float64)

    png_bytes, top_atoms = render_molecule_attribution_png(
        smiles=smiles,
        node_importance=node_importance,
        edge_index=edge_index.detach().cpu().numpy(),
        edge_importance=edge_importance,
        top_k_atoms=top_k_atoms,
    )
    toxicophores = detect_toxicophores(smiles)
    alignment_note = _assess_alignment(smiles, top_atoms, toxicophores)

    return ExplanationResult(
        smiles=smiles,
        target_name=target_name,
        target_index=target_idx,
        predicted_prob=pred_prob,
        node_importance=node_importance,
        edge_importance=edge_importance,
        matched_toxicophores=toxicophores,
        alignment_note=alignment_note,
        svg_or_png_bytes=png_bytes,
    )


def save_explanation_png(result: ExplanationResult, output_path: Path) -> Path:
    """Save an ExplanationResult image to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(result.svg_or_png_bytes)
    return output_path