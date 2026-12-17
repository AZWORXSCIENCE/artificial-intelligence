"""Educational Python examples for Unsupervised Learning.

Concept ID: artificial-intelligence.fundamentals.unsupervised-learning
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
            raise ValueError(f"All rows of {name} must have identical dimensions.")
        rows.append(v)
    return rows


def euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute Euclidean (L2) distance between two equal-dimensional vectors."""
    va = _validate_vector(a, "a")
    vb = _validate_vector(b, "b")
    if len(va) != len(vb):
        raise ValueError("Vectors a and b must have identical dimensions.")
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(va, vb)))


def standardize_features(
    X: Sequence[Sequence[float]],
) -> Dict[str, Union[List[List[float]], List[float]]]:
    """Standardize each feature column to zero mean and unit population std."""
    rows = _validate_matrix(X, "X")
    n = len(rows)
    d = len(rows[0])
    means = [sum(rows[i][j] for i in range(n)) / n for j in range(d)]
    stds = [math.sqrt(sum((rows[i][j] - means[j]) ** 2 for i in range(n)) / n) for j in range(d)]
    for j, s in enumerate(stds):
        if s == 0.0:
            raise ValueError(f"Feature column {j} has zero variance and cannot be standardized.")
    scaled = [[(rows[i][j] - means[j]) / stds[j] for j in range(d)] for i in range(n)]
    return {"scaled": scaled, "means": means, "stds": stds}


def wcss(
    X: Sequence[Sequence[float]],
    assignments: Sequence[int],
    centroids: Sequence[Sequence[float]],
) -> float:
    """Compute Within-Cluster Sum of Squares (WCSS / inertia)."""
    rows = _validate_matrix(X, "X")
    cents = _validate_matrix(centroids, "centroids")
    if len(rows[0]) != len(cents[0]):
        raise ValueError("X and centroids must have identical feature dimensions.")
    if not isinstance(assignments, (list, tuple)) or len(assignments) != len(rows):
        raise ValueError("assignments length must match number of rows in X.")
    k = len(cents)
    total = 0.0
    for row, cid in zip(rows, assignments):
        if isinstance(cid, bool) or not isinstance(cid, int) or not (0 <= cid < k):
            raise ValueError("Each cluster assignment must be an integer in [0, K-1].")
        c = cents[cid]
        total += sum((xj - cj) ** 2 for xj, cj in zip(row, c))
    return total


def kmeans_lloyd(
    X: Sequence[Sequence[float]],
    initial_centroids: Sequence[Sequence[float]],
    max_iter: int = 100,
    tol: float = 1e-12,
    empty_cluster_policy: str = "error",
) -> Dict[str, object]:
    """Run deterministic Lloyd's K-means clustering from explicit initial centroids."""
    rows = _validate_matrix(X, "X")
    centroids = [c[:] for c in _validate_matrix(initial_centroids, "initial_centroids")]
    if len(rows[0]) != len(centroids[0]):
        raise ValueError("X and initial_centroids must have identical feature dimensions.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1 or max_iter > 10000:
        raise ValueError("max_iter must be an integer in [1, 10000].")
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or float(tol) < 0.0 or not math.isfinite(float(tol)):
        raise ValueError("tol must be a finite non-negative number.")
    if empty_cluster_policy not in ("error", "keep"):
        raise ValueError("empty_cluster_policy must be 'error' or 'keep'.")

    k = len(centroids)
    d = len(rows[0])
    wcss_history: List[float] = []
    assignments: List[int] = [0] * len(rows)
    converged = False
    empty_clusters_encountered = False
    iterations = 0

    for it in range(1, max_iter + 1):
        iterations = it
        new_assignments: List[int] = []
        for row in rows:
            best_c = 0
            best_dist_sq = float("inf")
            for c_idx, c in enumerate(centroids):
                dist_sq = sum((xj - cj) ** 2 for xj, cj in zip(row, c))
                if dist_sq < best_dist_sq:
                    best_dist_sq = dist_sq
                    best_c = c_idx
            new_assignments.append(best_c)

        assignments = new_assignments
        new_centroids: List[List[float]] = []
        for c_idx in range(k):
            members = [rows[i] for i, a in enumerate(assignments) if a == c_idx]
            if len(members) == 0:
                empty_clusters_encountered = True
                if empty_cluster_policy == "error":
                    raise ValueError(f"Empty cluster encountered at centroid index {c_idx}.")
                new_centroids.append(centroids[c_idx][:])
            else:
                new_centroids.append([sum(m[j] for m in members) / len(members) for j in range(d)])

        max_shift = max(
            math.sqrt(sum((a - b) ** 2 for a, b in zip(old_c, new_c)))
            for old_c, new_c in zip(centroids, new_centroids)
        )
        centroids = new_centroids
        wcss_history.append(wcss(rows, assignments, centroids))
        if max_shift <= float(tol):
            converged = True
            break

    return {
        "assignments": assignments,
        "centroids": centroids,
        "wcss": wcss_history[-1],
        "iterations": iterations,
        "converged": converged,
        "wcss_history": wcss_history,
        "empty_clusters_encountered": empty_clusters_encountered,
    }


def _canonicalize_unit_vector_2d(v: Tuple[float, float]) -> List[float]:
    norm = math.hypot(v[0], v[1])
    if norm == 0.0:
        return [1.0, 0.0]
    u0, u1 = v[0] / norm, v[1] / norm
    if u0 < -1e-15 or (abs(u0) <= 1e-15 and u1 < 0.0):
        u0, u1 = -u0, -u1
    return [u0, u1]


def pca_2d(X: Sequence[Sequence[float]], ddof: int = 1) -> Dict[str, object]:
    """Compute exact closed-form 2D Principal Component Analysis."""
    rows = _validate_matrix(X, "X")
    if len(rows[0]) != 2:
        raise ValueError("pca_2d requires 2-dimensional observations (2 columns).")
    if isinstance(ddof, bool) or ddof not in (0, 1):
        raise ValueError("ddof must be 0 or 1.")
    n = len(rows)
    if n <= ddof:
        raise ValueError(f"Need at least {ddof + 1} observations for ddof={ddof}.")

    mean_x = sum(r[0] for r in rows) / n
    mean_y = sum(r[1] for r in rows) / n
    centered = [[r[0] - mean_x, r[1] - mean_y] for r in rows]

    denom = n - ddof
    a = sum(c[0] * c[0] for c in centered) / denom
    b = sum(c[0] * c[1] for c in centered) / denom
    c_val = sum(c[1] * c[1] for c in centered) / denom

    trace = a + c_val
    disc = math.sqrt(max(0.0, (a - c_val) ** 2 + 4.0 * b * b))
    lam1 = 0.5 * (trace + disc)
    lam2 = max(0.0, 0.5 * (trace - disc))

    isotropic_tie = disc <= 1e-14 * max(1.0, trace)
    degenerate_zero_variance = trace <= 1e-15

    if degenerate_zero_variance or isotropic_tie:
        u1, u2 = [1.0, 0.0], [0.0, 1.0]
    elif abs(b) > 1e-15:
        u1 = _canonicalize_unit_vector_2d((lam1 - c_val, b))
        u2 = _canonicalize_unit_vector_2d((-u1[1], u1[0]))
    else:
        if a >= c_val:
            u1, u2 = [1.0, 0.0], [0.0, 1.0]
        else:
            u1, u2 = [0.0, 1.0], [1.0, 0.0]

    evr: Optional[List[float]] = None if degenerate_zero_variance else [lam1 / trace, lam2 / trace]
    scores = [[c[0] * u1[0] + c[1] * u1[1], c[0] * u2[0] + c[1] * u2[1]] for c in centered]
    reconstructed_1d = [[mean_x + s[0] * u1[0], mean_y + s[0] * u1[1]] for s in scores]
    recon_mse_1d = sum((r[0] - rec[0]) ** 2 + (r[1] - rec[1]) ** 2 for r, rec in zip(rows, reconstructed_1d)) / n

    return {
        "mean": [mean_x, mean_y],
        "covariance": [[a, b], [b, c_val]],
        "eigenvalues": [lam1, lam2],
        "components": [u1, u2],
        "explained_variance_ratio": evr,
        "scores": scores,
        "reconstructed_1d": reconstructed_1d,
        "reconstruction_mse_1d": recon_mse_1d,
        "isotropic_tie": isotropic_tie,
        "degenerate_zero_variance": degenerate_zero_variance,
    }
