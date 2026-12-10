"""Shared evaluation metrics and validation-only threshold tuning for ToxiNex."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

TARGET_NAMES: List[str] = ["NR-AR", "SR-MMP", "SR-p53"]


def _validate_arrays(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate shapes, finiteness of probabilities, and construct binary validity mask."""
    true_arr = np.asarray(y_true, dtype=np.float64)
    prob_arr = np.asarray(y_prob, dtype=np.float64)

    if true_arr.ndim == 1:
        true_arr = true_arr[:, None]
    if prob_arr.ndim == 1:
        prob_arr = prob_arr[:, None]

    if true_arr.shape != prob_arr.shape:
        raise ValueError(
            f"Shape mismatch between y_true {true_arr.shape} and y_prob {prob_arr.shape}"
        )
    if true_arr.shape[1] != len(TARGET_NAMES):
        raise ValueError(
            f"Expected {len(TARGET_NAMES)} target columns ({TARGET_NAMES}), got {true_arr.shape[1]}"
        )
    if not np.all(np.isfinite(prob_arr)):
        raise ValueError("y_prob contains NaN or infinite values.")

    if valid_mask is None:
        mask_arr = np.isfinite(true_arr).astype(np.float64)
    else:
        mask_arr = np.asarray(valid_mask, dtype=np.float64)
        if mask_arr.ndim == 1:
            mask_arr = mask_arr[:, None]
        if mask_arr.shape != true_arr.shape:
            raise ValueError(
                f"Shape mismatch between valid_mask {mask_arr.shape} and y_true {true_arr.shape}"
            )
        mask_arr = ((mask_arr > 0.5) & np.isfinite(true_arr)).astype(np.float64)

    return true_arr, prob_arr, mask_arr


def tune_thresholds_on_val(
    y_true_val: np.ndarray,
    y_prob_val: np.ndarray,
    valid_mask_val: Optional[np.ndarray] = None,
    candidate_thresholds: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Tune per-target probability thresholds strictly on the validation split to maximize Macro F1."""
    true_arr, prob_arr, mask_arr = _validate_arrays(y_true_val, y_prob_val, valid_mask_val)

    if candidate_thresholds is None:
        thresholds = np.round(np.linspace(0.05, 0.95, 91), 4)
    else:
        thresholds = np.asarray(candidate_thresholds, dtype=np.float64)

    tuned: Dict[str, float] = {}
    for idx, target in enumerate(TARGET_NAMES):
        active = mask_arr[:, idx] > 0.5
        y_t = true_arr[active, idx].astype(int)
        y_p = prob_arr[active, idx]

        if y_t.size == 0 or np.unique(y_t).size < 2:
            tuned[target] = 0.5
            continue

        best_thresh = 0.5
        best_f1 = -1.0
        for thresh in thresholds:
            preds = (y_p >= thresh).astype(int)
            score = float(f1_score(y_t, preds, average="macro", zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_thresh = float(thresh)

        tuned[target] = best_thresh

    return tuned


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Compute per-target and mean ROC-AUC, PR-AUC, and thresholded Macro F1 using validity masks."""
    true_arr, prob_arr, mask_arr = _validate_arrays(y_true, y_prob, valid_mask)
    active_thresholds = thresholds if thresholds is not None else {t: 0.5 for t in TARGET_NAMES}

    per_target: Dict[str, Dict[str, Optional[float]]] = {}
    roc_aucs: List[float] = []
    pr_aucs: List[float] = []
    macro_f1s: List[float] = []
    valid_counts: Dict[str, int] = {}

    for idx, target in enumerate(TARGET_NAMES):
        active = mask_arr[:, idx] > 0.5
        n_valid = int(np.sum(active))
        valid_counts[target] = n_valid

        if n_valid == 0:
            per_target[target] = {
                "roc_auc": None,
                "pr_auc": None,
                "macro_f1": None,
                "threshold": float(active_thresholds.get(target, 0.5)),
                "n_valid": 0,
                "n_positive": 0,
            }
            continue

        y_t = true_arr[active, idx].astype(int)
        y_p = prob_arr[active, idx]
        n_pos = int(np.sum(y_t == 1))
        thresh = float(active_thresholds.get(target, 0.5))
        y_pred = (y_p >= thresh).astype(int)

        roc_val: Optional[float] = None
        pr_val: Optional[float] = None
        if np.unique(y_t).size >= 2:
            roc_val = float(roc_auc_score(y_t, y_p))
            pr_val = float(average_precision_score(y_t, y_p))
            roc_aucs.append(roc_val)
            pr_aucs.append(pr_val)

        f1_val = float(f1_score(y_t, y_pred, average="macro", zero_division=0))
        macro_f1s.append(f1_val)

        per_target[target] = {
            "roc_auc": roc_val,
            "pr_auc": pr_val,
            "macro_f1": f1_val,
            "threshold": thresh,
            "n_valid": n_valid,
            "n_positive": n_pos,
        }

    return {
        "mean_roc_auc": float(np.mean(roc_aucs)) if roc_aucs else None,
        "mean_pr_auc": float(np.mean(pr_aucs)) if pr_aucs else None,
        "mean_macro_f1": float(np.mean(macro_f1s)) if macro_f1s else None,
        "valid_counts": valid_counts,
        "per_target": per_target,
    }


def save_metrics_report(report: Dict[str, object], output_path: Path) -> None:
    """Persist evaluation metrics JSON cleanly."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)