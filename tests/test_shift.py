import numpy as np
import pytest

from rule_out.shift import CORRUPTIONS, brightness, contrast, corrupt, mixture_ks, shift_alarm


def _images(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(40, 216, (5, 28, 28)).astype(np.uint8)


@pytest.mark.parametrize("kind", CORRUPTIONS)
def test_corruptions_keep_shape_and_dtype(kind: str) -> None:
    out = corrupt(_images(), kind, 0.5)
    assert out.shape == (5, 28, 28)
    assert out.dtype == np.uint8


@pytest.mark.parametrize(("kind", "neutral"), [("blur", 0.0), ("noise", 0.0), ("contrast", 1.0)])
def test_neutral_strength_changes_nothing(kind: str, neutral: float) -> None:
    images = _images()
    np.testing.assert_array_equal(corrupt(images, kind, neutral), images)


def test_brightness_and_contrast_move_in_the_right_direction() -> None:
    images = _images()
    assert brightness(images, 0.1).mean() > images.mean()
    assert contrast(images, 0.5).std() < images.std()


def _calibration(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    scores = np.concatenate([rng.normal(2, 1, 400), rng.normal(-2, 1, 150)])
    labels = np.concatenate([np.ones(400, dtype=np.int64), np.zeros(150, dtype=np.int64)])
    return scores, labels


def test_mixture_ks_recovers_prevalence() -> None:
    rng = np.random.default_rng(0)
    scores, labels = _calibration(rng)
    target = np.concatenate([rng.normal(2, 1, 100), rng.normal(-2, 1, 4900)])  # 2% positive
    _, prevalence = mixture_ks(target, scores[labels == 1], scores[labels == 0])
    assert prevalence == pytest.approx(0.02, abs=0.02)


def test_alarm_stays_quiet_under_label_shift_only() -> None:
    rng = np.random.default_rng(1)
    scores, labels = _calibration(rng)
    target = np.concatenate([rng.normal(2, 1, 100), rng.normal(-2, 1, 4900)])
    assert not shift_alarm(target, scores, labels, n_null=100).alarm


def test_alarm_fires_when_positives_look_different() -> None:
    rng = np.random.default_rng(2)
    scores, labels = _calibration(rng)
    target = np.concatenate([rng.normal(0, 1, 1000), rng.normal(-2, 1, 4000)])
    assert shift_alarm(target, scores, labels, n_null=100).alarm


def test_alarm_rejects_too_few_null_draws_for_its_level() -> None:
    rng = np.random.default_rng(3)
    scores, labels = _calibration(rng)
    with pytest.raises(ValueError, match="cannot reach"):
        shift_alarm(scores, scores, labels, n_null=50, level=0.99)
