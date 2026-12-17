"""Educational Python examples for Loss Functions and Optimization.

Concept ID: artificial-intelligence.fundamentals.loss-functions
Version: 0.1.0
License: NOASSERTION
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Union


def _validate_finite_seq(values: Sequence[float], name: str) -> List[float]:
    if not isinstance(values, (list, tuple)) or len(values) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of finite real numbers.")
    out: List[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"Elements of {name} must be real numbers.")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Elements of {name} must be finite.")
        out.append(fv)
    return out


def _validate_binary_targets(y_true: Sequence[int]) -> List[int]:
    if not isinstance(y_true, (list, tuple)) or len(y_true) == 0:
        raise ValueError("y_true must be a non-empty sequence of binary integers (0 or 1).")
    out: List[int] = []
    for v in y_true:
        if isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1):
            raise ValueError("y_true elements must be integer 0 or 1.")
        out.append(v)
    return out


def mse_loss(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute Mean Squared Error."""
    yt = _validate_finite_seq(y_true, "y_true")
    yp = _validate_finite_seq(y_pred, "y_pred")
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred must have identical lengths.")
    return sum((p - t) ** 2 for t, p in zip(yt, yp)) / len(yt)


def mae_loss(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute Mean Absolute Error."""
    yt = _validate_finite_seq(y_true, "y_true")
    yp = _validate_finite_seq(y_pred, "y_pred")
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred must have identical lengths.")
    return sum(abs(p - t) for t, p in zip(yt, yp)) / len(yt)


def mae_subgradient(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    zero_subgrad: float = 0.0,
) -> List[float]:
    """Compute a valid subgradient of MAE with respect to y_pred."""
    yt = _validate_finite_seq(y_true, "y_true")
    yp = _validate_finite_seq(y_pred, "y_pred")
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred must have identical lengths.")
    if isinstance(zero_subgrad, bool) or not isinstance(zero_subgrad, (int, float)) or not (-1.0 <= float(zero_subgrad) <= 1.0):
        raise ValueError("zero_subgrad must be a real number in [-1, 1].")
    n = len(yt)
    zg = float(zero_subgrad)
    grads: List[float] = []
    for t, p in zip(yt, yp):
        r = p - t
        if r > 0.0:
            grads.append(1.0 / n)
        elif r < 0.0:
            grads.append(-1.0 / n)
        else:
            grads.append(zg / n)
    return grads


def binary_cross_entropy(
    y_true: Sequence[int],
    p_pred: Sequence[float],
    eps: Optional[float] = None,
) -> float:
    """Compute mean Binary Cross-Entropy (natural logarithm)."""
    yt = _validate_binary_targets(y_true)
    pp = _validate_finite_seq(p_pred, "p_pred")
    if len(yt) != len(pp):
        raise ValueError("y_true and p_pred must have identical lengths.")
    if eps is not None:
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not (0.0 < float(eps) < 0.5):
            raise ValueError("eps must lie strictly in (0, 0.5).")
        ef = float(eps)
    total = 0.0
    for y, p in zip(yt, pp):
        if eps is None:
            if not (0.0 < p < 1.0):
                raise ValueError("p_pred must lie strictly in (0, 1) when eps is None.")
            pc = p
        else:
            if not (0.0 <= p <= 1.0):
                raise ValueError("p_pred must lie in [0, 1] before clipping.")
            pc = min(max(p, ef), 1.0 - ef)
        total += -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
    return total / len(yt)


def binary_cross_entropy_with_logits(
    y_true: Sequence[int],
    logits: Sequence[float],
) -> float:
    """Compute numerically stable mean BCE directly from real-valued logits."""
    yt = _validate_binary_targets(y_true)
    zs = _validate_finite_seq(logits, "logits")
    if len(yt) != len(zs):
        raise ValueError("y_true and logits must have identical lengths.")
    return sum(max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z))) for y, z in zip(yt, zs)) / len(yt)


def categorical_cross_entropy_with_logits(
    y_true_indices: Sequence[int],
    logits_batch: Sequence[Sequence[float]],
) -> float:
    """Compute numerically stable mean Categorical Cross-Entropy using log-sum-exp."""
    if not isinstance(logits_batch, (list, tuple)) or len(logits_batch) == 0:
        raise ValueError("logits_batch must be a non-empty 2D sequence.")
    if not isinstance(y_true_indices, (list, tuple)) or len(y_true_indices) != len(logits_batch):
        raise ValueError("y_true_indices length must match logits_batch length.")
    n_classes: Optional[int] = None
    total = 0.0
    for idx, (target, row) in enumerate(zip(y_true_indices, logits_batch)):
        z = _validate_finite_seq(row, f"logits_batch[{idx}]")
        if len(z) < 2:
            raise ValueError("Categorical cross-entropy requires at least 2 classes.")
        if n_classes is None:
            n_classes = len(z)
        elif len(z) != n_classes:
            raise ValueError("All logit vectors must have the same number of classes.")
        if isinstance(target, bool) or not isinstance(target, int) or not (0 <= target < n_classes):
            raise ValueError(f"Target class index at {idx} must be an integer in [0, {n_classes - 1}].")
        m = max(z)
        lse = m + math.log(sum(math.exp(zj - m) for zj in z))
        total += -(z[target] - lse)
    return total / len(logits_batch)


def regularized_mse_1d(
    x: Sequence[float],
    y: Sequence[float],
    weight: float,
    bias: float,
    l1_lambda: float = 0.0,
    l2_lambda: float = 0.0,
) -> float:
    """Compute L1/L2 regularized 1D linear regression MSE objective."""
    xs = _validate_finite_seq(x, "x")
    ys = _validate_finite_seq(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have identical lengths.")
    for name, val in (("weight", weight), ("bias", bias), ("l1_lambda", l1_lambda), ("l2_lambda", l2_lambda)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be a finite real number.")
    l1, l2 = float(l1_lambda), float(l2_lambda)
    if l1 < 0.0 or l2 < 0.0:
        raise ValueError("Regularization coefficients must be non-negative.")
    w, b = float(weight), float(bias)
    preds = [w * xi + b for xi in xs]
    return mse_loss(ys, preds) + l1 * abs(w) + l2 * (w ** 2)


def gradient_descent_quadratic_1d(
    curvature: float,
    x_star: float,
    x0: float,
    learning_rate: float,
    steps: int,
) -> Dict[str, Union[float, List[float]]]:
    """Run gradient descent on convex quadratic f(x) = 0.5 * curvature * (x - x_star)^2."""
    for name, val in (("curvature", curvature), ("x_star", x_star), ("x0", x0), ("learning_rate", learning_rate)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be a finite real number.")
    a, xs, x, lr = float(curvature), float(x_star), float(x0), float(learning_rate)
    if a <= 0.0:
        raise ValueError("curvature must be strictly positive.")
    if lr <= 0.0:
        raise ValueError("learning_rate must be strictly positive.")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0 or steps > 10000:
        raise ValueError("steps must be an integer in [0, 10000].")
    trajectory: List[float] = [x]
    for _ in range(steps):
        x = x - lr * (a * (x - xs))
        if not math.isfinite(x):
            raise OverflowError("Gradient descent diverged to non-finite value.")
        trajectory.append(x)
    return {
        "final_x": x,
        "final_loss": 0.5 * a * ((x - xs) ** 2),
        "contraction_factor": 1.0 - lr * a,
        "trajectory": trajectory,
    }
