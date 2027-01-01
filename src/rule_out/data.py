"""Load PneumoniaMNIST (source) and ChestMNIST (external) as binary pneumonia tasks.

Roles are fixed here so later code cannot mix them up:
  source: fit (train 85%), tune (train 15%), calib (official val), test (official test)
  external: recal (official val), test (official test). Never used for training.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import medmnist
import numpy as np
from sklearn.model_selection import train_test_split

TUNE_FRACTION = 0.15
SPLIT_SEED = 0
SOURCE_ROLES = ("fit", "tune", "calib", "test")
EXTERNAL_ROLES = ("recal", "test")


@dataclass(frozen=True)
class Split:
    name: str
    images: np.ndarray  # (n, size, size) uint8
    labels: np.ndarray  # (n,) int64, 1 = pneumonia


def label_index(flag: str, name: str) -> int:
    """Position of a named label in a MedMNIST dataset, read from medmnist.INFO."""
    labels: dict[str, str] = medmnist.INFO[flag]["label"]
    matches = [int(k) for k, v in labels.items() if v == name]
    if len(matches) != 1:
        raise ValueError(f"expected one '{name}' label in {flag}, found {matches}")
    return matches[0]


def fit_tune_indices(
    labels: np.ndarray, tune_fraction: float = TUNE_FRACTION, seed: int = SPLIT_SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified split of the official train set into fit and tune indices."""
    fit, tune = train_test_split(
        np.arange(len(labels)), test_size=tune_fraction, stratify=labels, random_state=seed
    )
    return np.sort(fit), np.sort(tune)


def source_indices(
    train_labels: np.ndarray,
    n_val: int,
    n_test: int,
    tune_fraction: float = TUNE_FRACTION,
    seed: int = SPLIT_SEED,
) -> dict[str, np.ndarray]:
    """Indices of each source role in the concatenation train + val + test."""
    n_train = len(train_labels)
    fit, tune = fit_tune_indices(train_labels, tune_fraction, seed)
    return {
        "fit": fit,
        "tune": tune,
        "calib": n_train + np.arange(n_val),
        "test": n_train + n_val + np.arange(n_test),
    }


def chest_binary(multi_labels: np.ndarray, pneumonia_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep pneumonia-present (1) and all-zero (0) rows; drop other findings.

    Returns the kept row indices and their binary labels.
    """
    positive = multi_labels[:, pneumonia_idx] == 1
    negative = multi_labels.sum(axis=1) == 0
    keep = np.flatnonzero(positive | negative)
    return keep, positive[keep].astype(np.int64)


def _load(flag: str, split: str, size: int, root: Path) -> tuple[np.ndarray, np.ndarray]:
    root.mkdir(parents=True, exist_ok=True)
    dataset_cls = getattr(medmnist, medmnist.INFO[flag]["python_class"])
    ds = dataset_cls(split=split, download=True, size=size, root=str(root))
    return np.asarray(ds.imgs), np.asarray(ds.labels)


def load_source(size: int, root: Path) -> dict[str, Split]:
    positive = label_index("pneumoniamnist", "pneumonia")
    parts = [_load("pneumoniamnist", s, size, root) for s in ("train", "val", "test")]
    images = np.concatenate([p[0] for p in parts])
    labels = np.concatenate([(p[1][:, 0] == positive).astype(np.int64) for p in parts])
    n_train, n_val, n_test = (len(p[1]) for p in parts)
    idx = source_indices(labels[:n_train], n_val, n_test)
    return {
        role: Split(f"source/{role}", images[idx[role]], labels[idx[role]]) for role in SOURCE_ROLES
    }


def load_external(size: int, root: Path) -> dict[str, Split]:
    pneumonia_idx = label_index("chestmnist", "pneumonia")
    splits = {}
    for role, official in zip(EXTERNAL_ROLES, ("val", "test"), strict=True):
        images, multi = _load("chestmnist", official, size, root)
        keep, labels = chest_binary(multi, pneumonia_idx)
        splits[role] = Split(f"external/{role}", images[keep], labels)
    return splits


def subsample(split: Split, n: int | None, seed: int = SPLIT_SEED) -> Split:
    """Random subset of at most n images, or the split unchanged when n is None."""
    if n is None or n >= len(split.labels):
        return split
    idx = np.sort(np.random.default_rng(seed).choice(len(split.labels), n, replace=False))
    return Split(split.name, split.images[idx], split.labels[idx])


def class_counts(splits: list[Split]) -> dict[str, dict[str, int]]:
    return {
        s.name: {"negative": int((s.labels == 0).sum()), "positive": int((s.labels == 1).sum())}
        for s in splits
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download data and report class counts.")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("reports/class_counts.json"))
    args = parser.parse_args()

    splits = [*load_source(args.size, args.root).values()]
    splits += [*load_external(args.size, args.root).values()]
    counts = class_counts(splits)
    for name, c in counts.items():
        print(f"{name:16s} negative={c['negative']:6d} positive={c['positive']:6d}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
