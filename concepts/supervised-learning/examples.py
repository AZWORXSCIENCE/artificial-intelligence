"""Educational Python examples for Supervised Learning.

Concept ID: artificial-intelligence.fundamentals.supervised-learning
Version: 0.1.0
License: NOASSERTION
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple, Union


def _validate_vector(vec: Sequence[float], name: str) -> List[float]:
    if not isinstance(vec, (list, tuple)) or len(vec) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of finite numbers.")
    out: List[float] = []
    for v in vec:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"Elements of {name} must be real numbers.")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Elements of {name} must be finite.")
        out.append(fv)
    return out


def _validate_matrix(X: Sequence[Sequence[float]], name: str = "X") -> List[List[float]]:
    if not isinstance(X, (list, tuple)) or len(X) == 0:
        raise ValueError(f"{name} must be a non-empty 2D sequence.")
    rows: List[List[float]] = []
    width: Optional[int] = None
    for idx, row in enumerate(X):
        v = _validate_vector(row, f"{name}[{idx}]")
        if width is None:
            width = len(v)
        elif len(v) != width:
            raise ValueError(f"All rows of {name} must have identical feature dimensions.")
        rows.append(v)
    return rows


def _solve_linear_system(A: List[List[float]], b: List[float], pivot_tol: float = 1e-12) -> List[float]:
    n = len(A)
    aug = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) <= pivot_tol:
            raise ValueError("Design matrix is singular or rank-deficient (perfect multicollinearity).")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot_val = aug[col][col]
        for r in range(col + 1, n):
            factor = aug[r][col] / pivot_val
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        rhs = aug[i][n] - sum(aug[i][j] * x[j] for j in range(i + 1, n))
        x[i] = rhs / aug[i][i]
    return x


def fit_ols_simple(x: Sequence[float], y: Sequence[float]) -> Dict[str, Optional[float]]:
    """Fit simple linear regression y_hat = intercept + slope * x by closed-form OLS."""
    xs = _validate_vector(x, "x")
    ys = _validate_vector(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have identical lengths.")
    if len(xs) < 2:
        raise ValueError("At least 2 observations are required for simple linear regression.")
    n = len(xs)
    x_bar = sum(xs) / n
    y_bar = sum(ys) / n
    sxx = sum((xi - x_bar) ** 2 for xi in xs)
    if sxx == 0.0:
        raise ValueError("Feature x has zero variance; OLS slope is undefined.")
    sxy = sum((xi - x_bar) * (yi - y_bar) for xi, yi in zip(xs, ys))
    slope = sxy / sxx
    intercept = y_bar - slope * x_bar
    preds = [intercept + slope * xi for xi in xs]
    sse = sum((yh - yi) ** 2 for yh, yi in zip(preds, ys))
    sst = sum((yi - y_bar) ** 2 for yi in ys)
    mse = sse / n
    r_squared: Optional[float] = None if sst == 0.0 else 1.0 - (sse / sst)
    return {"intercept": intercept, "slope": slope, "mse": mse, "r_squared": r_squared}


def fit_ols_multivariate(
    X: Sequence[Sequence[float]],
    y: Sequence[float],
    add_intercept: bool = True,
) -> List[float]:
    """Fit multivariate OLS via normal equations (X^T X) beta = X^T y."""
    rows = _validate_matrix(X, "X")
    ys = _validate_vector(y, "y")
    if len(rows) != len(ys):
        raise ValueError("Number of rows in X must match length of y.")
    design = [[1.0] + r for r in rows] if add_intercept else [r[:] for r in rows]
    n_samples = len(design)
    n_params = len(design[0])
    if n_samples < n_params:
        raise ValueError("Underdetermined system: fewer observations than parameters.")
    xtx = [[0.0] * n_params for _ in range(n_params)]
    xty = [0.0] * n_params
    for i in range(n_samples):
        row = design[i]
        yi = ys[i]
        for j in range(n_params):
            xty[j] += row[j] * yi
            for k in range(n_params):
                xtx[j][k] += row[j] * row[k]
    return _solve_linear_system(xtx, xty)


def predict_linear(
    X: Sequence[Sequence[float]],
    coefficients: Sequence[float],
    has_intercept: bool = True,
) -> List[float]:
    """Predict continuous outputs from linear coefficients."""
    rows = _validate_matrix(X, "X")
    beta = _validate_vector(coefficients, "coefficients")
    expected_len = len(rows[0]) + (1 if has_intercept else 0)
    if len(beta) != expected_len:
        raise ValueError("Length of coefficients does not match feature dimension.")
    preds: List[float] = []
    for row in rows:
        if has_intercept:
            val = beta[0] + sum(w * xj for w, xj in zip(beta[1:], row))
        else:
            val = sum(w * xj for w, xj in zip(beta, row))
        preds.append(val)
    return preds


def sigmoid(z: float) -> float:
    """Compute numerically stable logistic sigmoid 1 / (1 + exp(-z))."""
    if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(float(z)):
        raise ValueError("z must be a finite real number.")
    zf = float(z)
    if zf >= 0.0:
        ez = math.exp(-zf)
        return 1.0 / (1.0 + ez)
    ez = math.exp(zf)
    return ez / (1.0 + ez)


def logistic_decision_boundary_1d(
    intercept: float,
    slope: float,
    threshold: float = 0.5,
) -> float:
    """Compute exact 1D logistic decision boundary x* where sigma(w0 + w1*x*) = threshold."""
    for name, val in (("intercept", intercept), ("slope", slope), ("threshold", threshold)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be a finite real number.")
    w0, w1, tau = float(intercept), float(slope), float(threshold)
    if w1 == 0.0:
        raise ValueError("slope must be non-zero to define a 1D decision boundary.")
    if not (0.0 < tau < 1.0):
        raise ValueError("threshold must lie strictly in (0, 1).")
    return (math.log(tau / (1.0 - tau)) - w0) / w1


def fit_logistic_regression_gd(
    X: Sequence[Sequence[float]],
    y: Sequence[int],
    learning_rate: float = 0.5,
    iterations: int = 200,
) -> Dict[str, Union[List[float], float]]:
    """Train binary logistic regression via deterministic batch gradient descent."""
    rows = _validate_matrix(X, "X")
    if not isinstance(y, (list, tuple)) or len(y) != len(rows):
        raise ValueError("y must be a sequence matching the number of rows in X.")
    ys: List[int] = []
    for v in y:
        if isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1):
            raise ValueError("y must contain binary integer labels 0 or 1.")
        ys.append(v)
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or float(learning_rate) <= 0.0 or not math.isfinite(float(learning_rate)):
        raise ValueError("learning_rate must be a finite positive number.")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1 or iterations > 50000:
        raise ValueError("iterations must be an integer between 1 and 50000.")

    n = len(rows)
    d = len(rows[0])
    w = [0.0] * d
    b = 0.0
    lr = float(learning_rate)
    for _ in range(iterations):
        grad_w = [0.0] * d
        grad_b = 0.0
        for row, yi in zip(rows, ys):
            z = b + sum(wj * xj for wj, xj in zip(w, row))
            p = sigmoid(z)
            diff = p - yi
            grad_b += diff
            for j in range(d):
                grad_w[j] += diff * row[j]
        b -= lr * (grad_b / n)
        for j in range(d):
            w[j] -= lr * (grad_w[j] / n)

    probs: List[float] = []
    total_loss = 0.0
    for row, yi in zip(rows, ys):
        z = b + sum(wj * xj for wj, xj in zip(w, row))
        probs.append(sigmoid(z))
        total_loss += max(z, 0.0) - z * yi + math.log1p(math.exp(-abs(z)))
    return {"weights": w, "bias": b, "final_loss": total_loss / n, "probabilities": probs}


def knn_classify(
    X_train: Sequence[Sequence[float]],
    y_train: Sequence[int],
    x_query: Sequence[float],
    k: int,
) -> int:
    """Classify a single query observation by Euclidean k-nearest neighbors."""
    rows = _validate_matrix(X_train, "X_train")
    query = _validate_vector(x_query, "x_query")
    if len(query) != len(rows[0]):
        raise ValueError("x_query dimension must match X_train feature dimension.")
    if not isinstance(y_train, (list, tuple)) or len(y_train) != len(rows):
        raise ValueError("y_train must match the number of rows in X_train.")
    labels: List[int] = []
    for v in y_train:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("y_train must contain integer class labels.")
        labels.append(v)
    if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > len(rows):
        raise ValueError("k must be an integer satisfying 1 <= k <= len(X_train).")

    scored: List[Tuple[float, int, int]] = []
    for idx, (row, lbl) in enumerate(zip(rows, labels)):
        dist_sq = sum((q - r) ** 2 for q, r in zip(query, row))
        scored.append((dist_sq, idx, lbl))
    scored.sort(key=lambda item: (item[0], item[1]))
    top_k = scored[:k]
    counts: Dict[int, int] = {}
    for _, _, lbl in top_k:
        counts[lbl] = counts.get(lbl, 0) + 1
    return min(counts.keys(), key=lambda lbl: (-counts[lbl], lbl))
