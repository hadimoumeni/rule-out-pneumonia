from itertools import combinations

import numpy as np

from rule_out.data import chest_binary, label_index, source_indices


def _synthetic_labels(n: int, pos_rate: float, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).random(n) < pos_rate).astype(np.int64)


def test_source_roles_never_overlap_and_cover_everything() -> None:
    train_labels = _synthetic_labels(1000, 0.74)
    idx = source_indices(train_labels, n_val=120, n_test=150)

    for a, b in combinations(idx, 2):
        assert np.intersect1d(idx[a], idx[b]).size == 0, f"{a} overlaps {b}"
    everything = np.concatenate(list(idx.values()))
    assert np.array_equal(np.sort(everything), np.arange(1000 + 120 + 150))


def test_fit_tune_split_is_stratified() -> None:
    train_labels = _synthetic_labels(1000, 0.74)
    idx = source_indices(train_labels, n_val=0, n_test=0)

    assert len(idx["tune"]) == 150
    for role in ("fit", "tune"):
        assert abs(train_labels[idx[role]].mean() - train_labels.mean()) < 0.01


def test_chest_binary_keeps_pneumonia_and_all_clear_only() -> None:
    multi = np.array(
        [
            [0, 0, 0],  # no finding -> negative
            [0, 1, 0],  # pneumonia only -> positive
            [1, 1, 0],  # pneumonia plus another finding -> positive
            [1, 0, 0],  # other finding only -> excluded
            [0, 0, 1],  # other finding only -> excluded
        ]
    )
    keep, labels = chest_binary(multi, pneumonia_idx=1)

    assert keep.tolist() == [0, 1, 2]
    assert labels.tolist() == [0, 1, 1]


def test_pneumonia_index_comes_from_medmnist_info() -> None:
    assert label_index("chestmnist", "pneumonia") == 6
    assert label_index("pneumoniamnist", "pneumonia") == 1
