"""Tests for the class-conditional split conformal rule in rule_out.conformal.

Skipped until conformal.py exists.
"""

import numpy as np
import pytest

conformal = pytest.importorskip("rule_out.conformal")
Decision = conformal.Decision
Thresholds = conformal.Thresholds
fit_thresholds = conformal.fit_thresholds
decide = conformal.decide
miss_rate_beta = conformal.miss_rate_beta


def _scores(rng: np.random.Generator, n_pos: int, n_neg: int) -> tuple[np.ndarray, np.ndarray]:
    scores = np.concatenate([rng.normal(1.0, 1.0, n_pos), rng.normal(-1.0, 1.0, n_neg)])
    labels = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])
    return scores, labels


def _rule(scores: np.ndarray, t: "conformal.Thresholds") -> np.ndarray:
    """The decision rule written out independently of conformal.decide."""
    rules_out_pneumonia = scores < t.t_pos
    rules_out_normal = scores > t.t_neg
    expected = np.full(scores.shape, int(Decision.DEFER))
    expected[rules_out_pneumonia & ~rules_out_normal] = int(Decision.CLEAR)
    expected[rules_out_normal & ~rules_out_pneumonia] = int(Decision.FLAG)
    return expected


@pytest.mark.parametrize(("alpha", "n_pos"), [(0.05, 59), (0.05, 100), (0.10, 39), (0.20, 24)])
def test_average_miss_rate_is_at_most_alpha(alpha: float, n_pos: int) -> None:
    # n_pos chosen so some cases make floor(alpha * (n_pos + 1)) / (n_pos + 1) exactly alpha,
    # the tightest the guarantee allows.
    rng = np.random.default_rng(0)
    n_draws, n_test = 2000, 400
    misses = np.empty(n_draws)
    for i in range(n_draws):
        calib_scores, calib_labels = _scores(rng, n_pos, 80)
        t = fit_thresholds(calib_scores, calib_labels, alpha=alpha, beta=0.10)
        test_pos = rng.normal(1.0, 1.0, n_test)
        misses[i] = np.mean(decide(test_pos, t) == Decision.CLEAR)

    monte_carlo_se = misses.std(ddof=1) / np.sqrt(n_draws)
    assert misses.mean() <= alpha + 3 * monte_carlo_se


def test_thresholds_are_the_kth_order_statistics() -> None:
    pos = np.arange(1.0, 20.0)  # 19 positives: k = floor(0.10 * 20) = 2 -> 2nd smallest
    neg = -np.arange(1.0, 10.0)  # 9 negatives: k = floor(0.20 * 10) = 2 -> 2nd largest
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(19, dtype=np.int64), np.zeros(9, dtype=np.int64)])

    t = fit_thresholds(scores, labels, alpha=0.10, beta=0.20)

    assert t.t_pos == 2.0
    assert t.t_neg == -2.0


def test_too_few_positives_never_clears() -> None:
    rng = np.random.default_rng(1)
    scores, labels = _scores(rng, n_pos=10, n_neg=200)  # floor(0.05 * 11) = 0

    t = fit_thresholds(scores, labels, alpha=0.05, beta=0.10)
    probe = np.concatenate([np.linspace(-1e6, 1e6, 10_001), [-np.inf, np.finfo(float).min]])

    assert t.t_pos == -np.inf
    assert not np.any(decide(probe, t) == Decision.CLEAR)


def test_too_few_negatives_never_flags() -> None:
    rng = np.random.default_rng(2)
    scores, labels = _scores(rng, n_pos=200, n_neg=5)  # floor(0.10 * 6) = 0

    t = fit_thresholds(scores, labels, alpha=0.05, beta=0.10)
    probe = np.concatenate([np.linspace(-1e6, 1e6, 10_001), [np.inf, np.finfo(float).max]])

    assert t.t_neg == np.inf
    assert not np.any(decide(probe, t) == Decision.FLAG)


@pytest.mark.parametrize(
    ("t_pos", "t_neg", "expected"),
    [
        # thresholds apart: the middle band rules out neither -> DEFER
        (-1.0, 1.0, ["CLEAR", "DEFER", "DEFER", "DEFER", "DEFER", "FLAG", "FLAG"]),
        # thresholds crossed: the middle band rules out both -> DEFER
        (1.0, -1.0, ["CLEAR", "CLEAR", "DEFER", "DEFER", "FLAG", "FLAG", "FLAG"]),
    ],
)
def test_decisions_on_both_sides_of_crossing(
    t_pos: float, t_neg: float, expected: list[str]
) -> None:
    # includes scores exactly on each threshold: ties never rule anything out
    scores = np.array([-2.0, -1.0, -0.5, 0.0, 1.0, 1.5, 2.0])

    got = decide(scores, Thresholds(t_pos=t_pos, t_neg=t_neg))

    assert [Decision(d).name for d in got] == expected


def test_decisions_are_exhaustive_and_exclusive() -> None:
    rng = np.random.default_rng(3)
    scores = np.concatenate([rng.normal(0.0, 2.0, 500), [-np.inf, np.inf, 0.0]])
    for _ in range(200):
        t_pos, t_neg = rng.normal(0.0, 2.0, 2)  # crossed about half the time
        t = Thresholds(t_pos=float(t_pos), t_neg=float(t_neg))

        got = np.asarray(decide(scores, t))

        assert got.shape == scores.shape
        assert set(np.unique(got)) <= {int(d) for d in Decision}
        np.testing.assert_array_equal(got, _rule(scores, t))


def test_miss_rate_across_calibration_draws_follows_beta() -> None:
    from scipy import stats
    from scipy.special import ndtr

    rng = np.random.default_rng(4)
    alpha, n_pos = 0.05, 99
    below = np.empty(3000)
    for i in range(len(below)):
        t = fit_thresholds(*_scores(rng, n_pos, 50), alpha=alpha)
        below[i] = ndtr(t.t_pos - 1.0)  # exact P(score < t_pos) for a N(1, 1) positive

    theory = miss_rate_beta(alpha, n_pos)
    assert theory is not None
    assert theory.mean() <= alpha
    assert stats.kstest(below, theory.cdf).pvalue > 0.01


def test_miss_rate_beta_is_none_when_k_is_zero() -> None:
    assert miss_rate_beta(0.05, 10) is None


def test_t_pos_ignores_negatives_so_prevalence_cannot_move_it() -> None:
    rng = np.random.default_rng(5)
    scores, labels = _scores(rng, n_pos=200, n_neg=50)
    more_negatives = np.concatenate([scores, rng.normal(-1.0, 1.0, 5000)])
    more_labels = np.concatenate([labels, np.zeros(5000, dtype=np.int64)])

    few = fit_thresholds(scores, labels)
    many = fit_thresholds(more_negatives, more_labels)

    assert few.t_pos == many.t_pos
