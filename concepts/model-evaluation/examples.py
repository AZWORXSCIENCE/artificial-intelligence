"""Educational Python examples for Model Evaluation.

Concept ID: artificial-intelligence.fundamentals.model-evaluation
Version: 0.1.0
License: NOASSERTION
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple


def _validate_binary(seq: Sequence[int], name: str) -> List[int]:
    if not isinstance(seq, (list, tuple)) or len(seq) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of binary integers (0 or 1).")
    out: List[int] = []
    for v in seq:
        if isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1):
            raise ValueError(f"All elements of {name} must be integer 0 or 1.")
        out.append(v)
    return out


def _validate_real_seq(seq: Sequence[float], name: str) -> List[float]:
    if not isinstance(seq, (list, tuple)) or len(seq) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of finite real numbers.")
    out: List[float] = []
    for v in seq:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"Elements of {name} must be real numbers.")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Elements of {name} must be finite.")
        out.append(fv)
    return out


def confusion_matrix_binary(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, int]:
    """Compute binary confusion matrix counts (tp, fp, tn, fn)."""
    yt = _validate_binary(y_true, "y_true")
    yp = _validate_binary(y_pred, "y_pred")
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred must have identical lengths.")
    tp = sum(1 for t, p in zip(yt, yp) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(yt, yp) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(yt, yp) if t == 0 and p == 0)
    fn = sum(1 for t, p in zip(yt, yp) if t == 1 and p == 0)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, Optional[float]]:
    """Compute accuracy, precision, recall, specificity, and F1 score (None if undefined)."""
    cm = confusion_matrix_binary(y_true, y_pred)
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total
    precision: Optional[float] = None if (tp + fp) == 0 else tp / (tp + fp)
    recall: Optional[float] = None if (tp + fn) == 0 else tp / (tp + fn)
    specificity: Optional[float] = None if (tn + fp) == 0 else tn / (tn + fp)
    if precision is None or recall is None or (precision + recall) == 0.0:
        f1: Optional[float] = None
    else:
        f1 = (2.0 * precision * recall) / (precision + recall)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
    }


def roc_curve_and_auc(y_true: Sequence[int], scores: Sequence[float]) -> Dict[str, object]:
    """Compute tie-aware ROC curve points and exact trapezoidal AUC (Fawcett 2006)."""
    yt = _validate_binary(y_true, "y_true")
    sc = _validate_real_seq(scores, "scores")
    if len(yt) != len(sc):
        raise ValueError("y_true and scores must have identical lengths.")
    n_pos = sum(yt)
    n_neg = len(yt) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC curve and AUC are undefined when y_true contains only one class.")

    paired = sorted(zip(sc, yt), key=lambda item: item[0], reverse=True)
    fprs: List[float] = [0.0]
    tprs: List[float] = [0.0]
    thresholds: List[Optional[float]] = [None]
    tp = 0
    fp = 0
    i = 0
    n = len(paired)
    while i < n:
        curr_score = paired[i][0]
        while i < n and paired[i][0] == curr_score:
            if paired[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        fprs.append(fp / n_neg)
        tprs.append(tp / n_pos)
        thresholds.append(curr_score)

    auc = 0.0
    for idx in range(1, len(fprs)):
        auc += 0.5 * (tprs[idx] + tprs[idx - 1]) * (fprs[idx] - fprs[idx - 1])
    return {"fpr": fprs, "tpr": tprs, "thresholds": thresholds, "auc": auc}


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, Optional[float]]:
    """Compute MAE, MSE, RMSE, and R^2 (None when target variance is zero)."""
    yt = _validate_real_seq(y_true, "y_true")
    yp = _validate_real_seq(y_pred, "y_pred")
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred must have identical lengths.")
    n = len(yt)
    mae = sum(abs(t - p) for t, p in zip(yt, yp)) / n
    sse = sum((t - p) ** 2 for t, p in zip(yt, yp))
    mse = sse / n
    rmse = math.sqrt(mse)
    y_bar = sum(yt) / n
    sst = sum((t - y_bar) ** 2 for t in yt)
    r2: Optional[float] = None if sst == 0.0 else 1.0 - (sse / sst)
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}


def brier_score_and_ece(y_true: Sequence[int], probs: Sequence[float], n_bins: int = 5) -> Dict[str, float]:
    """Compute Brier score and equal-width Expected Calibration Error (ECE)."""
    yt = _validate_binary(y_true, "y_true")
    ps = _validate_real_seq(probs, "probs")
    if len(yt) != len(ps):
        raise ValueError("y_true and probs must have identical lengths.")
    if any(p < 0.0 or p > 1.0 for p in ps):
        raise ValueError("All predicted probabilities must lie in [0, 1].")
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1 or n_bins > 1000:
        raise ValueError("n_bins must be an integer in [1, 1000].")
    n = len(yt)
    brier = sum((p - y) ** 2 for y, p in zip(yt, ps)) / n
    ece = 0.0
    for m in range(n_bins):
        low = m / n_bins
        high = (m + 1) / n_bins
        if m == 0:
            members = [(y, p) for y, p in zip(yt, ps) if low <= p <= high]
        else:
            members = [(y, p) for y, p in zip(yt, ps) if low < p <= high]
        if len(members) > 0:
            acc_bin = sum(y for y, _ in members) / len(members)
            conf_bin = sum(p for _, p in members) / len(members)
            ece += (len(members) / n) * abs(acc_bin - conf_bin)
    return {"brier_score": brier, "ece": ece}


def kfold_indices(n_samples: int, k: int, shuffle: bool = False, seed: int = 0) -> List[Tuple[List[int], List[int]]]:
    """Generate deterministic K-fold (train_indices, val_indices) partitions."""
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 2:
        raise ValueError("n_samples must be an integer >= 2.")
    if isinstance(k, bool) or not isinstance(k, int) or k < 2 or k > n_samples:
        raise ValueError("k must be an integer satisfying 2 <= k <= n_samples.")
    if not isinstance(shuffle, bool):
        raise TypeError("shuffle must be a boolean.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    indices = list(range(n_samples))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(indices)
    base_size, remainder = divmod(n_samples, k)
    folds: List[List[int]] = []
    start = 0
    for fold_idx in range(k):
        size = base_size + (1 if fold_idx < remainder else 0)
        folds.append(indices[start : start + size])
        start += size
    splits: List[Tuple[List[int], List[int]]] = []
    for fold_idx in range(k):
        val_idx = folds[fold_idx]
        val_set = set(val_idx)
        train_idx = [idx for idx in indices if idx not in val_set]
        splits.append((train_idx, val_idx))
    return splits


def accuracy_standard_error(n_correct: int, n_total: int) -> Dict[str, float]:
    """Compute binomial proportion accuracy, standard error, and normal 95% CI."""
    if isinstance(n_total, bool) or not isinstance(n_total, int) or n_total < 1:
        raise ValueError("n_total must be a positive integer.")
    if isinstance(n_correct, bool) or not isinstance(n_correct, int) or not (0 <= n_correct <= n_total):
        raise ValueError("n_correct must be an integer satisfying 0 <= n_correct <= n_total.")
    p_hat = n_correct / n_total
    se = math.sqrt(p_hat * (1.0 - p_hat) / n_total)
    margin = 1.96 * se
    return {
        "accuracy": p_hat,
        "standard_error": se,
        "ci95_low": max(0.0, p_hat - margin),
        "ci95_high": min(1.0, p_hat + margin),
    }
