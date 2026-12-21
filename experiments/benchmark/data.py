"""Staged benchmark datasets, deterministic stratified splits and normalization."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SEARCH_SPLIT

CACHE_DIR = Path(__file__).resolve().parent / ".cache"
_EPSILON = 1e-8
_DATASET_NAMES = ("mnist", "fashion_mnist", "cifar10", "cifar100", "svhn")


@dataclass
class StagedDataset:
    training_examples: np.ndarray
    training_labels: np.ndarray
    validation_examples: np.ndarray
    validation_labels: np.ndarray
    testing_examples: np.ndarray
    testing_labels: np.ndarray
    input_shape: tuple


def normalize_per_channel(x: np.ndarray) -> tuple:
    """Normalize NCHW data by per-channel mean/std over N,H,W.

    Returns the float32 normalized array and a stats dict with ``mean`` and
    ``std`` arrays of shape ``(C,)``.
    """
    x = np.asarray(x)
    if x.ndim != 4:
        raise ValueError(f"Expected 4D NCHW array, got shape {x.shape}")
    x64 = x.astype(np.float64, copy=False)
    mean = x64.mean(axis=(0, 2, 3))
    std = x64.std(axis=(0, 2, 3))
    normalized = ((x64 - mean[None, :, None, None]) /
                  (std[None, :, None, None] + _EPSILON)).astype(np.float32)
    stats = {"mean": mean, "std": std}
    return normalized, stats


def _apply_stats(x: np.ndarray, stats: dict) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    mean = np.asarray(stats["mean"], dtype=np.float64)[None, :, None, None]
    std = np.asarray(stats["std"], dtype=np.float64)[None, :, None, None]
    return ((x64 - mean) / (std + _EPSILON)).astype(np.float32)


def _allocate_counts(y: np.ndarray, n_select: int) -> tuple:
    """Allocate ``n_select`` draws across classes proportionally to their counts."""
    y = np.asarray(y)
    if n_select < 0 or n_select > len(y):
        raise ValueError(f"Cannot select {n_select} items from {len(y)} examples")
    classes, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    if n_select == 0:
        return classes, inverse, np.zeros(len(classes), dtype=np.int64)
    exact = counts.astype(np.float64) * n_select / len(y)
    alloc = np.floor(exact).astype(np.int64)
    remainder = int(n_select - alloc.sum())
    if remainder > 0:
        order = np.argsort(-(exact - alloc), kind="stable")
        for idx in order[:remainder]:
            alloc[idx] += 1
    return classes, inverse, alloc


def _stratified_select(y: np.ndarray, indices: np.ndarray, n_select: int, seed: int) -> np.ndarray:
    y = np.asarray(y)
    indices = np.asarray(indices, dtype=np.int64)
    if len(y) != len(indices):
        raise ValueError("y and indices must have the same length")
    classes, inverse, alloc = _allocate_counts(y, int(n_select))
    rng = np.random.RandomState(seed)
    selected = []
    for class_idx in range(len(classes)):
        need = int(alloc[class_idx])
        if need == 0:
            continue
        class_positions = np.flatnonzero(inverse == class_idx)
        chosen = rng.choice(class_positions, size=need, replace=False)
        selected.append(indices[chosen])
    if not selected:
        return np.array([], dtype=np.int64)
    return np.sort(np.concatenate(selected)).astype(np.int64)


def stratified_split_indices(y: np.ndarray, n_val: int, seed: int) -> tuple:
    """Return sorted, disjoint (train, val) indices partitioning all examples."""
    y = np.asarray(y)
    all_indices = np.arange(len(y), dtype=np.int64)
    val_idx = _stratified_select(y, all_indices, int(n_val), seed)
    mask = np.ones(len(y), dtype=bool)
    mask[val_idx] = False
    train_idx = all_indices[mask]
    return train_idx, val_idx


def stratified_subset_indices(y: np.ndarray, indices: np.ndarray, n_select: int, seed: int) -> np.ndarray:
    """Return sorted stratified subset indices drawn from ``indices``."""
    return _stratified_select(np.asarray(y), np.asarray(indices, dtype=np.int64), int(n_select), seed)


def _to_nchw(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim == 3:
        return arr[:, None, :, :]
    if arr.ndim == 4:
        if arr.shape[1] not in (1, 3) and arr.shape[-1] in (1, 3):
            return arr.transpose(0, 3, 1, 2)
        return arr
    raise ValueError(f"Expected 3D or 4D image array, got shape {arr.shape}")


def split_cache_path(name: str, root: str, seed: int) -> Path:
    """Path of the cached split indices for a dataset/seed pair."""
    return CACHE_DIR / f"{name}_seed{int(seed)}_splits.npz"


def _search_split_indices(train_y: np.ndarray, seed: int) -> tuple:
    train_y = np.asarray(train_y)
    n_total = len(train_y)
    if n_total < 2:
        raise ValueError("Need at least two training examples to create splits")
    n_val = min(int(SEARCH_SPLIT["val_per_dataset"]), max(1, n_total // 5), n_total - 1)
    train_pool, val_idx = stratified_split_indices(train_y, n_val, seed)
    n_train = min(int(SEARCH_SPLIT["train_per_dataset"]), len(train_pool))
    search_idx = stratified_subset_indices(train_y[train_pool], train_pool, n_train, seed)
    return search_idx, val_idx


def _build_staged_datasets(
    name: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    search_idx: np.ndarray,
    val_idx: np.ndarray,
) -> dict:
    raw_train_x = _to_nchw(train_x).astype(np.float32, copy=False)
    raw_test_x = _to_nchw(test_x).astype(np.float32, copy=False)
    raw_train_y = np.asarray(train_y, dtype=np.int64)
    raw_test_y = np.asarray(test_y, dtype=np.int64)
    input_shape = tuple(int(dim) for dim in raw_train_x.shape[1:])

    # Search dataset: normalization stats from the 10k search training subset only.
    search_stats = normalize_per_channel(raw_train_x[search_idx])[1]
    search_train_x = _apply_stats(raw_train_x[search_idx], search_stats)
    search_val_x = _apply_stats(raw_train_x[val_idx], search_stats)
    search_test_x = _apply_stats(raw_test_x, search_stats)
    search_ds = StagedDataset(
        training_examples=search_train_x,
        training_labels=raw_train_y[search_idx].copy(),
        validation_examples=search_val_x,
        validation_labels=raw_train_y[val_idx].copy(),
        testing_examples=search_test_x,
        testing_labels=raw_test_y.copy(),
        input_shape=input_shape,
    )

    # Final dataset: retrain on the full official train set; stats from that train set only.
    final_stats = normalize_per_channel(raw_train_x)[1]
    final_train_x = _apply_stats(raw_train_x, final_stats)
    final_val_x = _apply_stats(raw_train_x[val_idx], final_stats)
    final_test_x = _apply_stats(raw_test_x, final_stats)
    final_ds = StagedDataset(
        training_examples=final_train_x,
        training_labels=raw_train_y.copy(),
        validation_examples=final_val_x,
        validation_labels=raw_train_y[val_idx].copy(),
        testing_examples=final_test_x,
        testing_labels=raw_test_y.copy(),
        input_shape=input_shape,
    )
    return {"search": search_ds, "final": final_ds}


def prepare_staged_datasets(
    name: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    seed: int = 0,
) -> dict:
    """Build search/final staged datasets from raw in-memory arrays."""
    if name not in _DATASET_NAMES:
        raise ValueError(f"Unknown dataset: {name!r}")
    search_idx, val_idx = _search_split_indices(np.asarray(train_y), seed)
    return _build_staged_datasets(name, train_x, train_y, test_x, test_y, search_idx, val_idx)


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _load_raw_dataset(name: str, root: str, split: str) -> tuple:
    from torchvision import datasets as tv_datasets

    is_train = split == "train"
    if name == "mnist":
        dataset = tv_datasets.MNIST(root=root, train=is_train, download=True)
    elif name == "fashion_mnist":
        dataset = tv_datasets.FashionMNIST(root=root, train=is_train, download=True)
    elif name == "cifar10":
        dataset = tv_datasets.CIFAR10(root=root, train=is_train, download=True)
    elif name == "cifar100":
        dataset = tv_datasets.CIFAR100(root=root, train=is_train, download=True)
    elif name == "svhn":
        dataset = tv_datasets.SVHN(root=root, split=split, download=True)
    else:
        raise ValueError(f"Unknown dataset: {name!r}")

    data = _to_numpy(dataset.data)
    labels = getattr(dataset, "targets", None)
    if labels is None:
        labels = getattr(dataset, "labels", None)
    if labels is None:
        raise ValueError(f"Dataset {name!r} has no targets/labels attribute")
    labels = _to_numpy(labels).astype(np.int64)
    return data, labels


def _load_cached_indices(path: Path, n_total: int):
    if not path.exists():
        return None
    try:
        with np.load(path) as cached:
            search_idx = np.asarray(cached["search_train_idx"], dtype=np.int64)
            val_idx = np.asarray(cached["val_idx"], dtype=np.int64)
    except (OSError, KeyError, ValueError):
        return None
    if search_idx.ndim != 1 or val_idx.ndim != 1:
        return None
    if search_idx.size == 0 or val_idx.size == 0:
        return None
    if search_idx.min() < 0 or val_idx.min() < 0:
        return None
    if search_idx.max() >= n_total or val_idx.max() >= n_total:
        return None
    if np.intersect1d(search_idx, val_idx).size:
        return None
    return search_idx, val_idx


def make_staged_datasets(name: str, root: str = "./data", seed: int = 0) -> dict:
    """Load a torchvision dataset and return normalized search/final staged datasets."""
    if name not in _DATASET_NAMES:
        raise ValueError(f"Unknown dataset: {name!r}")

    train_x, train_y = _load_raw_dataset(name, root, "train")
    test_x, test_y = _load_raw_dataset(name, root, "test")
    train_x = _to_nchw(train_x)
    test_x = _to_nchw(test_x)

    cache_path = split_cache_path(name, root, seed)
    cached = _load_cached_indices(cache_path, len(train_y))
    if cached is None:
        indices = _search_split_indices(train_y, seed)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, search_train_idx=indices[0], val_idx=indices[1])
    else:
        indices = cached
    return _build_staged_datasets(name, train_x, train_y, test_x, test_y, *indices)
