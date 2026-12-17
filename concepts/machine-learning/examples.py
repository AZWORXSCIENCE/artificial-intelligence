"""Educational Python examples for Machine Learning fundamentals.

Concept ID: artificial-intelligence.fundamentals.machine-learning
Version: 0.1.0
License: NOASSERTION

All functions are deterministic, bounded, pure (no external I/O or global RNG
mutation), and rely solely on the Python 3 standard library.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple, Union


def _validate_finite_sequence(values: Sequence[float], name: str) -> List[float]:
    if not isinstance(values, (list, tuple)) or len(values) == 0:
        raise ValueError(f"{name} must be a non-empty list or tuple of finite numbers.")
    out: List[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"All elements of {name} must be real numbers.")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"All elements of {name} must be finite.")
        out.append(fv)
    return out


def _validate_binary_labels(labels: Sequence[int], name: str) -> List[int]:
    if not isinstance(labels, (list, tuple)) or len(labels) == 0:
        raise ValueError(f"{name} must be a non-empty list or tuple of binary labels (0 or 1).")
    out: List[int] = []
    for v in labels:
        if isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1):
            raise ValueError(f"All elements of {name} must be integer 0 or 1.")
        out.append(v)
    return out


def empirical_risk_squared_error(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> float:
    """Compute empirical risk under squared error loss: (1/n) * sum((y_pred - y_true)^2)."""
    yt = _validate_finite_sequence(y_true, "y_true")
    yp = _validate_finite_sequence(y_pred, "y_pred")
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred must have identical lengths.")
    n = len(yt)
    return sum((p - t) ** 2 for t, p in zip(yt, yp)) / n


def empirical_risk_zero_one(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> float:
    """Compute empirical risk under 0-1 classification loss: (1/n) * sum(I(y_pred != y_true))."""
    yt = _validate_binary_labels(y_true, "y_true")
    yp = _validate_binary_labels(y_pred, "y_pred")
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred must have identical lengths.")
    n = len(yt)
    return sum(1 for t, p in zip(yt, yp) if t != p) / n


def predict_1d_threshold_classifier(
    x: Sequence[float],
    threshold: float,
    direction: int = 1,
) -> List[int]:
    """Predict binary labels using a 1D decision stump: I(direction * (x - threshold) >= 0)."""
    xs = _validate_finite_sequence(x, "x")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
        raise ValueError("threshold must be a finite real number.")
    if isinstance(direction, bool) or direction not in (-1, 1):
        raise ValueError("direction must be +1 or -1.")
    t = float(threshold)
    return [1 if direction * (xi - t) >= 0.0 else 0 for xi in xs]


def fit_1d_threshold_classifier(
    x: Sequence[float],
    y: Sequence[int],
) -> Dict[str, Union[float, int]]:
    """Find an Empirical Risk Minimizer over 1D decision stumps (0-1 loss).

    Candidate thresholds are exact midpoints between consecutive unique sorted
    feature values, plus outer bounds (min_x - 1.0, max_x + 1.0).
    Deterministic tie-breaking: lowest empirical risk, then direction +1 before -1,
    then smallest threshold.
    """
    xs = _validate_finite_sequence(x, "x")
    ys = _validate_binary_labels(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have identical lengths.")

    unique_x = sorted(set(xs))
    candidates: List[float] = [unique_x[0] - 1.0]
    for i in range(len(unique_x) - 1):
        candidates.append(0.5 * (unique_x[i] + unique_x[i + 1]))
    candidates.append(unique_x[-1] + 1.0)

    best_risk = float("inf")
    best_threshold = candidates[0]
    best_direction = 1

    for direction in (1, -1):
        for thresh in candidates:
            preds = predict_1d_threshold_classifier(xs, thresh, direction)
            risk = empirical_risk_zero_one(ys, preds)
            if risk < best_risk:
                best_risk = risk
                best_threshold = thresh
                best_direction = direction

    return {
        "threshold": best_threshold,
        "direction": best_direction,
        "empirical_risk": best_risk,
    }


def generalization_gap(train_risk: float, test_risk: float) -> float:
    """Compute empirical generalization gap: test_risk - train_risk."""
    for name, val in (("train_risk", train_risk), ("test_risk", test_risk)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be a finite real number.")
        if float(val) < 0.0:
            raise ValueError(f"{name} must be non-negative.")
    return float(test_risk) - float(train_risk)


def bias_variance_decomposition(
    predictions_across_datasets: Sequence[float],
    true_value: float,
    noise_variance: float = 0.0,
) -> Dict[str, float]:
    """Verify the bias-variance-noise decomposition at a fixed query point x0."""
    preds = _validate_finite_sequence(predictions_across_datasets, "predictions_across_datasets")
    if isinstance(true_value, bool) or not isinstance(true_value, (int, float)) or not math.isfinite(float(true_value)):
        raise ValueError("true_value must be a finite real number.")
    if isinstance(noise_variance, bool) or not isinstance(noise_variance, (int, float)) or not math.isfinite(float(noise_variance)):
        raise ValueError("noise_variance must be a finite real number.")
    if float(noise_variance) < 0.0:
        raise ValueError("noise_variance must be non-negative.")

    f0 = float(true_value)
    sigma2 = float(noise_variance)
    m = len(preds)
    mean_pred = sum(preds) / m
    bias = mean_pred - f0
    bias_sq = bias ** 2
    variance = sum((p - mean_pred) ** 2 for p in preds) / m
    expected_mse = bias_sq + variance + sigma2
    direct_mse = sum((p - f0) ** 2 for p in preds) / m + sigma2

    return {
        "mean_prediction": mean_pred,
        "bias": bias,
        "bias_squared": bias_sq,
        "variance": variance,
        "irreducible_error": sigma2,
        "expected_mse": expected_mse,
        "direct_mse_check": direct_mse,
    }


def deterministic_train_test_split(
    n_samples: int,
    test_fraction: float,
    seed: int,
) -> Tuple[List[int], List[int]]:
    """Create deterministic, disjoint train and test index lists using a local RNG."""
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 2:
        raise ValueError("n_samples must be an integer >= 2.")
    if isinstance(test_fraction, bool) or not isinstance(test_fraction, (int, float)) or not (0.0 < float(test_fraction) < 1.0):
        raise ValueError("test_fraction must lie strictly in (0, 1).")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    n_test = max(1, min(n_samples - 1, int(round(n_samples * float(test_fraction)))))
    indices = list(range(n_samples))
    rng = random.Random(seed)
    rng.shuffle(indices)
    test_idx = sorted(indices[:n_test])
    train_idx = sorted(indices[n_test:])
    return train_idx, test_idx
