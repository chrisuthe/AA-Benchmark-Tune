"""Pure scoring metrics over paired (prediction, ground-truth) arrays. No I/O."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score


def pearson(pred: list[float], truth: list[float]) -> float:
    """Pearson linear correlation between predictions and continuous truth."""
    r, _p = pearsonr(np.asarray(pred), np.asarray(truth))
    return float(r)


def spearman(pred: list[float], truth: list[float]) -> float:
    """Spearman rank correlation between predictions and continuous truth."""
    rho, _p = spearmanr(np.asarray(pred), np.asarray(truth))
    return float(rho)


def mae(pred: list[float], truth: list[float]) -> float:
    """Mean absolute error between predictions and truth (same scale assumed)."""
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(truth))))


def r2(pred: list[float], truth: list[float]) -> float:
    """Coefficient of determination (R^2) of predictions vs continuous truth.

    Meaningful when predictions are on the truth's scale (the probe). The
    zero-shot margin is on a different (0-1 calibrated) scale, so its R^2 is
    scale-dependent and read with the same caveat as MAE.
    """
    return float(r2_score(np.asarray(truth), np.asarray(pred)))


def auc(pred: list[float], label: list[int]) -> float:
    """Area under the ROC curve for binary labels."""
    return float(roc_auc_score(np.asarray(label), np.asarray(pred)))


def pr_auc(pred: list[float], label: list[int]) -> float:
    """Area under the precision-recall curve (average precision) for binary labels."""
    return float(average_precision_score(np.asarray(label), np.asarray(pred)))


def accuracy(pred: list[float], label: list[int], threshold: float = 0.5) -> float:
    """Fraction correct when thresholding predictions at `threshold`."""
    p = (np.asarray(pred) >= threshold).astype(int)
    return float(np.mean(p == np.asarray(label)))


def reliability_bins(
    pred: list[float], label: list[int], n_bins: int = 10
) -> list[tuple[float, float, int]]:
    """Bin predictions in [0,1]; return (bin_center, observed_positive_rate, count).

    Only non-empty bins are returned.
    """
    p = np.asarray(pred, dtype=float)
    y = np.asarray(label, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out: list[tuple[float, float, int]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        count = int(mask.sum())
        if count == 0:
            continue
        center = float((lo + hi) / 2.0)
        rate = float(y[mask].mean())
        out.append((center, rate, count))
    return out
