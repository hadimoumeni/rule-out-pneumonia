"""Study settings, read from a YAML file in configs/."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from rule_out.model import TrainConfig


@dataclass(frozen=True)
class EvalConfig:
    alpha: float
    beta: float
    alpha_grid: list[float]
    n_bootstrap: int
    single_seed: int  # fixed in advance, never picked by performance
    stress: dict[str, list[float]]  # corruption -> strengths
    alarm_null_draws: int
    alarm_level: float


@dataclass(frozen=True)
class Config:
    data_root: Path
    image_size: int
    subset: int | None  # cap on images per split, for smoke runs
    seeds: list[int]
    out_dir: Path
    reports_dir: Path
    train: TrainConfig
    eval: EvalConfig


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(path.read_text())
    return Config(
        data_root=Path(raw["data_root"]),
        image_size=int(raw["image_size"]),
        subset=raw.get("subset"),
        seeds=[int(s) for s in raw["seeds"]],
        out_dir=Path(raw["out_dir"]),
        reports_dir=Path(raw["reports_dir"]),
        train=TrainConfig(**raw["train"]),
        eval=EvalConfig(**raw["eval"]),
    )
