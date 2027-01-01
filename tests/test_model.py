import numpy as np
import pytest
import torch

from rule_out.data import Split
from rule_out.model import TrainConfig, augment, build_model, predict_logits, to_tensor, train


@pytest.mark.parametrize("size", [28, 64])
def test_model_returns_one_logit_per_image(size: int) -> None:
    x = torch.zeros(3, 1, size, size)
    assert predict_logits(build_model(), x).shape == (3,)


def test_to_tensor_scales_to_unit_range() -> None:
    images = np.array([[[0, 255]]], dtype=np.uint8)
    x = to_tensor(images, torch.device("cpu"))
    assert x.shape == (1, 1, 1, 2)
    assert x.min() == -1.0
    assert x.max() == 1.0


def test_augment_keeps_shape_and_zero_strength_is_identity() -> None:
    x = torch.randn(4, 1, 28, 28, generator=torch.Generator().manual_seed(0))
    assert augment(x, 10.0, 0.05).shape == x.shape
    torch.testing.assert_close(
        augment(x, 0.0, 0.0), x, atol=1e-4, rtol=0
    )  # grid_sample rounding is ~1e-5


def test_training_learns_a_trivial_signal() -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 64)
    images = np.where(labels[:, None, None] == 1, 200, 50).astype(np.uint8)
    images = np.broadcast_to(images, (64, 28, 28)).copy()
    split = Split("synthetic", images, labels)
    cfg = TrainConfig(epochs=5, batch_size=16, patience=5)

    model, history = train(split, split, cfg, seed=0, device=torch.device("cpu"))
    logits = predict_logits(model, to_tensor(images, torch.device("cpu")))

    assert history.tune_loss[history.best_epoch] < history.tune_loss[0]
    assert np.mean((logits > 0) == labels) > 0.9
