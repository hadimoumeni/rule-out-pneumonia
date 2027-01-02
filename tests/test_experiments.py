import numpy as np

from rule_out.experiments import add_ensemble, promise_vs_reality


def _logits_and_labels() -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    rng = np.random.default_rng(0)
    labels = {s: rng.integers(0, 2, 300) for s in ("source/calib", "source/test")}
    logits = {
        f"seed{i}": {s: labels[s] * 2.0 + rng.normal(0, 1, 300) for s in labels} for i in range(3)
    }
    return logits, labels


def test_ensemble_is_the_mean_logit() -> None:
    logits, _ = _logits_and_labels()
    ensemble = add_ensemble(logits)["ensemble"]["source/test"]
    expected = np.mean([logits[f"seed{i}"]["source/test"] for i in range(3)], axis=0)
    np.testing.assert_allclose(ensemble, expected)


def test_thresholds_never_depend_on_test_labels() -> None:
    logits, labels = _logits_and_labels()
    grid = [0.05, 0.10]
    flipped = {**labels, "source/test": 1 - labels["source/test"]}

    a = promise_vs_reality(logits, labels, ["seed0"], "source/test", grid, 0.1, n_boot=10)
    b = promise_vs_reality(logits, flipped, ["seed0"], "source/test", grid, 0.1, n_boot=10)

    assert len(a["seed0"]) == len(grid)
    for ra, rb in zip(a["seed0"], b["seed0"], strict=True):
        assert (ra["t_pos"], ra["t_neg"]) == (rb["t_pos"], rb["t_neg"])
