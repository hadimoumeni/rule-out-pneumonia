"""Classification, calibration and decision metrics, with bootstrap intervals."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

from rule_out.conformal import Decision


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float  # 95% bootstrap interval
    high: float


def auroc(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(roc_auc_score(labels, probs))


def sensitivity(probs: np.ndarray, labels: np.ndarray, cutoff: float = 0.5) -> float:
    return float(np.mean(probs[labels == 1] >= cutoff))


def specificity(probs: np.ndarray, labels: np.ndarray, cutoff: float = 0.5) -> float:
    return float(np.mean(probs[labels == 0] < cutoff))


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of the predicted class's confidence, equal-width bins."""
    confidence = np.maximum(probs, 1 - probs)
    correct = (probs >= 0.5) == (labels == 1)
    bins = np.minimum(((confidence - 0.5) * 2 * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(total)


def miss_rate(decisions: np.ndarray, labels: np.ndarray) -> float:
    """Share of pneumonia cases sent to CLEAR."""
    return float(np.mean(decisions[labels == 1] == Decision.CLEAR))


def false_flag_rate(decisions: np.ndarray, labels: np.ndarray) -> float:
    """Share of normal cases sent to FLAG."""
    return float(np.mean(decisions[labels == 0] == Decision.FLAG))


def deferral_rate(decisions: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(decisions == Decision.DEFER))


Metric = Callable[[np.ndarray, np.ndarray], float]


def bootstrap(
    metric: Metric, values: np.ndarray, labels: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> Estimate:
    """Percentile interval from resampling images with replacement, stratified by class
    so every resample has both classes (AUROC and per-class rates need them)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        stats[i] = metric(values[idx], labels[idx])
    low, high = np.percentile(stats, [2.5, 97.5])
    return Estimate(metric(values, labels), float(low), float(high))
