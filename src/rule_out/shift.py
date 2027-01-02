"""Distribution shift: synthetic image corruptions (experiment D) and a label-free alarm."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter


def _to_uint8(x: np.ndarray) -> np.ndarray:
    return np.asarray(np.clip(np.rint(x), 0, 255), dtype=np.uint8)


def blur(images: np.ndarray, sigma: float) -> np.ndarray:
    return _to_uint8(gaussian_filter(images.astype(np.float64), sigma=(0, sigma, sigma)))


def noise(images: np.ndarray, std: float, seed: int = 0) -> np.ndarray:
    """Gaussian noise; std is in units of the full pixel range."""
    rng = np.random.default_rng(seed)
    return _to_uint8(images + rng.normal(0, std * 255, images.shape))


def contrast(images: np.ndarray, factor: float) -> np.ndarray:
    """Scale each image's deviation from its own mean by factor."""
    x = images.astype(np.float64)
    mean = x.mean(axis=(1, 2), keepdims=True)
    return _to_uint8(mean + factor * (x - mean))


def brightness(images: np.ndarray, shift: float) -> np.ndarray:
    """Add shift, in units of the full pixel range."""
    return _to_uint8(images + shift * 255)


CORRUPTIONS: dict[str, Callable[[np.ndarray, float], np.ndarray]] = {
    "blur": blur,
    "noise": noise,
    "contrast": contrast,
    "brightness": brightness,
}


def corrupt(images: np.ndarray, kind: str, strength: float) -> np.ndarray:
    return CORRUPTIONS[kind](images, strength)


@dataclass(frozen=True)
class AlarmResult:
    statistic: float  # KS distance to the best-fitting mixture of calibration classes
    prevalence: float  # fitted share of pneumonia in the unlabelled scores
    p_value: float
    alarm: bool


def _ecdf(sample: np.ndarray, at: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.sort(sample), at, side="right") / len(sample)


def mixture_ks(
    target: np.ndarray, pos: np.ndarray, neg: np.ndarray, grid: int = 201
) -> tuple[float, float]:
    """Smallest KS distance between target and p*F_pos + (1-p)*F_neg over p in [0, 1].

    Fitting p first means a change in prevalence alone is not counted as a shift.
    """
    x = np.sort(target)
    upper = np.arange(1, len(x) + 1) / len(x)
    lower = upper - 1 / len(x)
    f_pos, f_neg = _ecdf(pos, x), _ecdf(neg, x)
    p = np.linspace(0, 1, grid)[:, None]
    mix = p * f_pos + (1 - p) * f_neg
    ks = np.maximum(np.abs(upper - mix), np.abs(lower - mix)).max(axis=1)
    best = int(np.argmin(ks))
    return float(ks[best]), float(p[best, 0])


def shift_alarm(
    target: np.ndarray,
    calib_scores: np.ndarray,
    calib_labels: np.ndarray,
    n_null: int = 200,
    level: float = 0.99,
    seed: int = 0,
) -> AlarmResult:
    """Test, without target labels, whether target scores are a mixture of the two
    calibration class distributions.

    The null distribution is a parametric bootstrap: resample the calibration classes
    (their own estimation noise), draw a same-sized target from the fitted mixture, and
    recompute the statistic.
    """
    if 1 / (n_null + 1) >= 1 - level:
        raise ValueError(f"{n_null} null draws cannot reach a p-value below {1 - level:g}")
    rng = np.random.default_rng(seed)
    pos, neg = calib_scores[calib_labels == 1], calib_scores[calib_labels == 0]
    statistic, prevalence = mixture_ks(target, pos, neg)
    null = np.empty(n_null)
    for i in range(n_null):
        n_pos = rng.binomial(len(target), prevalence)
        fake = np.concatenate([rng.choice(pos, n_pos), rng.choice(neg, len(target) - n_pos)])
        null[i], _ = mixture_ks(fake, rng.choice(pos, len(pos)), rng.choice(neg, len(neg)))
    p_value = float((1 + np.sum(null >= statistic)) / (n_null + 1))
    return AlarmResult(statistic, prevalence, p_value, p_value < 1 - level)
