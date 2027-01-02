"""Class-conditional split conformal rule: CLEAR, FLAG or DEFER each image.

Guarantee: if calibration and new images are exchangeable, the expected share of
pneumonia cases sent to CLEAR is at most alpha. The expectation is over the draw of the
calibration set; any single calibration set can do better or worse (see miss_rate_beta).
"""

import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from scipy import stats


class Decision(IntEnum):
    CLEAR = 0
    FLAG = 1
    DEFER = 2


@dataclass(frozen=True)
class Thresholds:
    t_pos: float  # -inf when there are too few positives: nothing is ever CLEAR
    t_neg: float  # +inf when there are too few negatives: nothing is ever FLAG


def conformal_rank(level: float, n: int) -> int:
    """k = floor(level * (n + 1)). k = 0 means no threshold can honour the promise."""
    return math.floor(level * (n + 1))


def fit_thresholds(
    scores: np.ndarray, labels: np.ndarray, alpha: float = 0.05, beta: float = 0.10
) -> Thresholds:
    pos = np.sort(scores[labels == 1])
    neg = np.sort(scores[labels == 0])[::-1]
    k_pos = conformal_rank(alpha, len(pos))
    k_neg = conformal_rank(beta, len(neg))
    return Thresholds(
        t_pos=float(pos[k_pos - 1]) if k_pos > 0 else -math.inf,
        t_neg=float(neg[k_neg - 1]) if k_neg > 0 else math.inf,
    )


def decide(scores: np.ndarray, thresholds: Thresholds) -> np.ndarray:
    rules_out_pneumonia = scores < thresholds.t_pos
    rules_out_normal = scores > thresholds.t_neg
    decisions = np.full(scores.shape, int(Decision.DEFER))
    decisions[rules_out_pneumonia & ~rules_out_normal] = int(Decision.CLEAR)
    decisions[rules_out_normal & ~rules_out_pneumonia] = int(Decision.FLAG)
    return decisions


def miss_rate_beta(alpha: float, n_pos: int) -> stats.rv_continuous | None:
    """Distribution, over calibration draws, of P(score < t_pos) for a new positive.

    It is Beta(k, n_pos + 1 - k) under exchangeability with continuous scores. The miss
    rate is at most this, since a score below t_pos can still be DEFER. None if k = 0.
    """
    k = conformal_rank(alpha, n_pos)
    return stats.beta(k, n_pos + 1 - k) if k > 0 else None
