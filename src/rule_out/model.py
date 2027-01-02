"""ResNet-18 for small grayscale images, and the code to train and run it."""

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torchvision.models import resnet18

from rule_out.data import Split


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 40
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    max_rotation_deg: float = 10.0
    max_shift: float = 0.05  # fraction of image size


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    tune_loss: list[float] = field(default_factory=list)
    best_epoch: int = -1


def build_model() -> nn.Module:
    """ResNet-18 with one input channel and one output logit (pneumonia score).

    The stock 7x7 stride-2 stem plus max-pool shrinks a 28 px image to 7 px before any
    residual block, so it is replaced by a 3x3 stride-1 conv with no pooling.
    """
    model: nn.Module = resnet18(weights=None, num_classes=1)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def load_model(path: Path, device: torch.device) -> nn.Module:
    model = build_model()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_tensor(images: np.ndarray, device: torch.device) -> torch.Tensor:
    """uint8 (n, h, w) -> float (n, 1, h, w) in [-1, 1]."""
    x = torch.from_numpy(images).float().div(255.0).sub(0.5).div(0.5)
    return x.unsqueeze(1).to(device)


def augment(x: torch.Tensor, max_rotation_deg: float, max_shift: float) -> torch.Tensor:
    """Small random rotation and shift per image. No flips: they move the heart."""
    n = x.shape[0]
    angle = (torch.rand(n, device=x.device) * 2 - 1) * math.radians(max_rotation_deg)
    shift = (torch.rand(n, 2, device=x.device) * 2 - 1) * max_shift * 2  # grid spans [-1, 1]
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.stack(
        [torch.stack([cos, -sin, shift[:, 0]], 1), torch.stack([sin, cos, shift[:, 1]], 1)], 1
    )
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


@torch.no_grad()
def predict_logits(model: nn.Module, x: torch.Tensor, batch_size: int = 512) -> np.ndarray:
    model.eval()
    out = [model(x[i : i + batch_size]).squeeze(1) for i in range(0, len(x), batch_size)]
    return torch.cat(out).float().cpu().numpy()


def _mean_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    logits = torch.from_numpy(predict_logits(model, x)).to(y.device)
    return float(F.binary_cross_entropy_with_logits(logits, y))


def _train_epoch(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    cfg: TrainConfig,
) -> float:
    model.train()
    order = torch.randperm(len(x), device=x.device)
    total = 0.0
    for i in range(0, len(x), cfg.batch_size):
        idx = order[i : i + cfg.batch_size]
        xb = augment(x[idx], cfg.max_rotation_deg, cfg.max_shift)
        loss = F.binary_cross_entropy_with_logits(model(xb).squeeze(1), y[idx])
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]  # torch leaves backward untyped
        opt.step()
        total += loss.item() * len(idx)
    return total / len(x)


def train(
    fit: Split, tune: Split, cfg: TrainConfig, seed: int, device: torch.device
) -> tuple[nn.Module, History]:
    """Train on fit, keep the weights with the lowest tune loss."""
    torch.manual_seed(seed)
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    x_fit, y_fit = to_tensor(fit.images, device), torch.from_numpy(fit.labels).float().to(device)
    x_tune, y_tune = to_tensor(tune.images, device), torch.from_numpy(tune.labels).float()

    history = History()
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(cfg.epochs):
        history.train_loss.append(_train_epoch(model, opt, x_fit, y_fit, cfg))
        history.tune_loss.append(_mean_loss(model, x_tune, y_tune))
        sched.step()
        if history.tune_loss[-1] <= min(history.tune_loss):
            history.best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - history.best_epoch >= cfg.patience:
            break
    model.load_state_dict(best_state)
    return model, history
