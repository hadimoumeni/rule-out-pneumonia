import numpy as np
import pytest

from rule_out.calibrate import fit_temperature, probabilities
from rule_out.conformal import Decision
from rule_out.metrics import (
    auroc,
    bootstrap,
    deferral_rate,
    ece,
    false_flag_rate,
    miss_rate,
)


def _calibrated(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    probs = rng.uniform(0, 1, n)
    return probs, (rng.uniform(0, 1, n) < probs).astype(np.int64)


def test_ece_is_near_zero_when_perfectly_calibrated() -> None:
    probs, labels = _calibrated(200_000)
    assert ece(probs, labels) < 0.01


def test_ece_is_large_when_overconfident() -> None:
    probs, labels = _calibrated(200_000)
    overconfident = np.where(probs >= 0.5, 0.99, 0.01)
    assert ece(overconfident, labels) > 0.15


def test_temperature_recovers_a_known_scale() -> None:
    rng = np.random.default_rng(1)
    true_logits = rng.normal(0, 2, 50_000)
    labels = (rng.uniform(0, 1, 50_000) < probabilities(true_logits)).astype(np.int64)
    assert fit_temperature(3.0 * true_logits, labels) == pytest.approx(3.0, rel=0.05)


def test_decision_rates() -> None:
    c, f, d = Decision.CLEAR, Decision.FLAG, Decision.DEFER
    decisions = np.array([c, f, d, d, c, f, f, d])
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    assert miss_rate(decisions, labels) == 0.25
    assert false_flag_rate(decisions, labels) == 0.5
    assert deferral_rate(decisions, labels) == 0.375


def test_bootstrap_interval_contains_the_estimate() -> None:
    probs, labels = _calibrated(500)
    est = bootstrap(auroc, probs, labels, n_boot=300)
    assert est.low <= est.value <= est.high
    assert est.high - est.low < 0.15
