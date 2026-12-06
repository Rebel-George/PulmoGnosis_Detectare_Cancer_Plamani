"""DeLong's test for the difference between the AUCs of two models scored on the same patients.

Implements the fast algorithm of Sun & Xu (2014, IEEE Signal Processing Letters 21(11)) for the structural
components of DeLong, DeLong & Clarke-Pearson (1988). `delong_test` returns the AUC difference, its standard
error, the z statistic and the two-sided p-value; `auc_variance` gives the single-model variance used for
confidence intervals. The tests compare it with a direct O(n^2) computation.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _midrank(x: np.ndarray) -> np.ndarray:
    """Ranks (1-based) with ties given the average of the ranks they span."""
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    ranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out


def _structural_components(scores: np.ndarray, n_pos: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For models x patients scores with the positives first: AUC per model and the V10 / V01 components."""
    pos, neg = scores[:, :n_pos], scores[:, n_pos:]
    m, n = pos.shape[1], neg.shape[1]
    k = scores.shape[0]
    tx, ty, tz = (np.empty((k, size)) for size in (m, n, m + n))
    for r in range(k):
        tx[r], ty[r], tz[r] = _midrank(pos[r]), _midrank(neg[r]), _midrank(scores[r])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v10 = (tz[:, :m] - tx) / n
    v01 = 1.0 - (tz[:, m:] - ty) / m
    return aucs, v10, v01


def _prepare(y_true, *score_vectors):
    y = np.asarray(y_true).astype(int)
    raw = [np.asarray(s, float) for s in score_vectors]
    if any(s.shape != y.shape for s in raw):
        raise ValueError(f"scores and labels differ in length (labels {y.shape[0]}, scores {[s.shape[0] for s in raw]})")
    if not all(np.isfinite(s).all() for s in raw):
        raise ValueError("scores contain NaN or infinite values")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("DeLong needs both classes")
    order = np.argsort(-y, kind="stable")  # positives first
    return np.vstack([s[order] for s in raw]), int(y.sum())


def auc_variance(y_true, scores) -> tuple[float, float]:
    """(AUC, DeLong variance of the AUC) of one model."""
    matrix, n_pos = _prepare(y_true, scores)
    aucs, v10, v01 = _structural_components(matrix, n_pos)
    m, n = n_pos, matrix.shape[1] - n_pos
    return float(aucs[0]), float(np.cov(v10)[()] / m + np.cov(v01)[()] / n)


def delong_test(y_true, scores_a, scores_b) -> dict[str, float]:
    """Two-sided test of AUC(a) == AUC(b) on the same patients: {auc_a, auc_b, difference, se, z, p}."""
    matrix, n_pos = _prepare(y_true, scores_a, scores_b)
    aucs, v10, v01 = _structural_components(matrix, n_pos)
    m, n = n_pos, matrix.shape[1] - n_pos
    covariance = np.cov(v10) / m + np.cov(v01) / n  # 2 x 2 covariance of the two AUCs
    variance = covariance[0, 0] + covariance[1, 1] - 2.0 * covariance[0, 1]
    difference = float(aucs[0] - aucs[1])
    if variance <= 0:  # identical rankings (or a perfect pair): no evidence of a difference
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "difference": difference, "se": 0.0,
                "z": 0.0 if difference == 0 else float("inf"), "p": 1.0 if difference == 0 else 0.0}
    se = float(np.sqrt(variance))
    z = difference / se
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "difference": difference, "se": se, "z": float(z),
            "p": float(2.0 * stats.norm.sf(abs(z)))}
