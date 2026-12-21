from pathlib import Path

import numpy as np

import torchvision.datasets
from experiments.benchmark import data as bdata
from experiments.benchmark.data import (
    StagedDataset,
    make_staged_datasets,
    normalize_per_channel,
    prepare_staged_datasets,
    split_cache_path,
    stratified_split_indices,
    stratified_subset_indices,
)


def test_normalize_uses_training_stats_only():
    x = np.arange(2 * 1 * 2 * 2, dtype='float32').reshape(2, 1, 2, 2)
    norm, stats = normalize_per_channel(x)
    assert abs(norm.mean()) < 1e-5
    assert stats['mean'].shape == (1,)
    assert not np.allclose(x, norm)


def test_stratified_split_deterministic_and_balanced():
    y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
    tr, va = stratified_split_indices(y, 3, seed=7)
    assert np.array_equal(va, np.sort(va))
    assert len(va) == 3 and len(tr) == 7
    assert set(tr).isdisjoint(set(va)) and set(tr) | set(va) == set(range(len(y)))
    assert np.array_equal(va, stratified_split_indices(y, 3, seed=7)[1])
    assert not np.array_equal(va, stratified_split_indices(y, 3, seed=8)[1])


def test_subset_is_drawn_from_given_indices():
    y = np.array([0, 1] * 10)
    pool = np.arange(10, 20)
    sub = stratified_subset_indices(y[pool], pool, 6, seed=1)
    assert len(sub) == 6 and set(sub).issubset(set(pool))


def test_backend_validation_split_and_seed():
    import torch
    from deepswarm.model import PyTorchBackend, DynamicNet
    from experiments.benchmark.data import StagedDataset
    ds = StagedDataset(
        training_examples=np.random.RandomState(0).rand(8, 1, 8, 8).astype('float32'),
        training_labels=np.array([0, 1] * 4), validation_examples=np.random.RandomState(1).rand(4, 1, 8, 8).astype('float32'),
        validation_labels=np.array([0, 1, 0, 1]), testing_examples=np.random.RandomState(2).rand(4, 1, 8, 8).astype('float32'),
        testing_labels=np.array([0, 1, 0, 1]), input_shape=(1, 8, 8))
    model = DynamicNet([{'type': 'conv2d', 'filters': 4, 'kernel_size': 3, 'activation': 'relu'},
                        {'type': 'flatten'}, {'type': 'dense', 'units': 4, 'activation': 'relu'}], (1, 8, 8), 2)
    backend = PyTorchBackend()
    backend.train_model(model, ds, batch_size=4, epochs=1, learning_rate=1e-3, seed=0)
    acc = backend.evaluate_model(model, ds, batch_size=4, split="validation")
    assert 0.0 <= acc <= 100.0


def test_normalize_multichannel_shapes_and_stats():
    x = np.random.RandomState(0).rand(4, 3, 2, 2).astype('float32')
    norm, stats = normalize_per_channel(x)
    assert norm.shape == x.shape and norm.dtype == np.float32
    assert stats['mean'].shape == (3,) and stats['std'].shape == (3,)
    assert np.allclose(norm.mean(axis=(0, 2, 3)), 0.0, atol=1e-5)
    assert np.allclose(norm.std(axis=(0, 2, 3)), 1.0, atol=1e-4)


def test_stratified_split_and_subset_are_stratified():
    y = np.array([0] * 20 + [1] * 30 + [2] * 50)
    tr, va = stratified_split_indices(y, 10, seed=0)
    assert np.bincount(y[va], minlength=3).tolist() == [2, 3, 5]
    assert np.array_equal(tr, np.sort(tr)) and np.array_equal(va, np.sort(va))

    y2 = np.array([0] * 10 + [1] * 10)
    pool = np.arange(100, 120)
    sub = stratified_subset_indices(y2, pool, 5, seed=4)
    assert np.array_equal(sub, np.sort(sub))
    assert len(sub) == 5 and set(sub).issubset(set(pool))
    assert np.array_equal(sub, stratified_subset_indices(y2, pool, 5, seed=4))
    counts = np.bincount(y2[sub - pool[0]], minlength=2)
    assert sorted(counts.tolist()) == [2, 3]


def _raw_dataset(n_train=12000, n_test=100, channels=1, h=2, w=2, num_classes=10):
    rng = np.random.RandomState(42)
    train_y = (np.arange(n_train) % num_classes).astype(np.int64)
    test_y = (np.arange(n_test) % num_classes).astype(np.int64)
    train_x = rng.rand(n_train, channels, h, w).astype(np.float32)
    test_x = (rng.rand(n_test, channels, h, w).astype(np.float32) + 5.0)
    return train_x, train_y, test_x, test_y


def _apply_stats(x, stats):
    mean = stats['mean'][None, :, None, None]
    std = stats['std'][None, :, None, None]
    return ((x - mean) / (std + 1e-8)).astype(np.float32)


def test_prepare_staged_datasets_shapes_counts_and_labels():
    train_x, train_y, test_x, test_y = _raw_dataset()
    staged = prepare_staged_datasets("mnist", train_x, train_y, test_x, test_y, seed=0)
    assert set(staged) == {"search", "final"}
    search, final = staged["search"], staged["final"]
    assert isinstance(search, StagedDataset) and isinstance(final, StagedDataset)
    assert search.input_shape == (1, 2, 2)
    assert final.input_shape == (1, 2, 2)
    assert search.training_examples.shape == (10000, 1, 2, 2)
    assert search.validation_examples.shape == (2000, 1, 2, 2)
    assert search.testing_examples.shape == (100, 1, 2, 2)
    assert final.training_examples.shape == (12000, 1, 2, 2)
    assert final.validation_examples.shape == (2000, 1, 2, 2)
    assert final.testing_examples.shape == (100, 1, 2, 2)
    for ds in (search, final):
        for arr in (ds.training_examples, ds.validation_examples, ds.testing_examples):
            assert arr.dtype == np.float32
            assert arr.ndim == 4
        for arr in (ds.training_labels, ds.validation_labels, ds.testing_labels):
            assert arr.dtype == np.int64
    # Official test labels/order are untouched.
    assert np.array_equal(search.testing_labels, test_y)
    assert np.array_equal(final.testing_labels, test_y)
    # Multi-channel shape is preserved.
    train_x3, train_y3, test_x3, test_y3 = _raw_dataset(
        n_train=200, n_test=20, channels=3, h=4, w=4, num_classes=4
    )
    staged3 = prepare_staged_datasets("cifar10", train_x3, train_y3, test_x3, test_y3, seed=0)
    assert staged3["search"].input_shape == (3, 4, 4)
    assert staged3["final"].testing_examples.shape == (20, 3, 4, 4)


def test_prepare_isolated_splits_norm_stats_and_test_labels():
    seed = 3
    train_x, train_y, test_x, test_y = _raw_dataset()
    tr_pool, val_idx = stratified_split_indices(train_y, 2000, seed=seed)
    search_idx = stratified_subset_indices(train_y[tr_pool], tr_pool, 10000, seed=seed)
    assert set(search_idx).isdisjoint(set(val_idx))

    staged = prepare_staged_datasets("mnist", train_x, train_y, test_x, test_y, seed=seed)
    search, final = staged["search"], staged["final"]

    search_stats = normalize_per_channel(train_x[search_idx])[1]
    final_stats = normalize_per_channel(train_x)[1]
    # Stats for search and final are computed separately.
    assert not np.allclose(search_stats['mean'], final_stats['mean'])
    assert not np.allclose(search_stats['std'], final_stats['std'])

    assert np.allclose(search.training_examples, _apply_stats(train_x[search_idx], search_stats), atol=1e-5)
    assert np.allclose(search.validation_examples, _apply_stats(train_x[val_idx], search_stats), atol=1e-5)
    assert np.allclose(search.testing_examples, _apply_stats(test_x, search_stats), atol=1e-5)
    assert np.allclose(final.training_examples, _apply_stats(train_x, final_stats), atol=1e-5)
    assert np.allclose(final.validation_examples, _apply_stats(train_x[val_idx], final_stats), atol=1e-5)
    assert np.allclose(final.testing_examples, _apply_stats(test_x, final_stats), atol=1e-5)

    # Test normalization uses training stats only (test mean is >0, not centered).
    assert abs(float(final.testing_examples.mean())) > 0.5
    test_only_stats = normalize_per_channel(test_x)[1]
    assert not np.allclose(final.testing_examples, _apply_stats(test_x, test_only_stats))

    # Search train and validation are disjoint subsets of the official training data.
    assert np.array_equal(search.training_labels, train_y[search_idx])
    assert np.array_equal(search.validation_labels, train_y[val_idx])
    assert np.array_equal(final.training_labels, train_y)
    assert np.array_equal(final.validation_labels, train_y[val_idx])
    assert np.allclose(search.training_examples.mean(axis=(0, 2, 3)), 0.0, atol=1e-4)
    assert abs(search.training_examples.mean()) < 1e-4
    search_test_raw = (search.testing_examples * (search_stats['std'] + 1e-8)
                       + search_stats['mean']).reshape(len(test_x), -1)
    assert np.allclose(search_test_raw, test_x.reshape(len(test_x), -1), atol=1e-4)


def test_split_cache_path_under_gitignored_cache_dir():
    cache_dir = Path(bdata.__file__).resolve().parent / ".cache"
    p = split_cache_path("mnist", "./data", 0)
    assert isinstance(p, Path)
    assert p.parent == cache_dir
    assert p.suffix == ".npz"
    assert "mnist" in p.name and "0" in p.name
    assert p == split_cache_path("mnist", "./data", 0)
    assert p != split_cache_path("mnist", "./data", 1)
    assert p != split_cache_path("cifar10", "./data", 0)


def test_make_staged_datasets_mnist_uses_loader_and_cache(monkeypatch, tmp_path):
    rng = np.random.RandomState(0)
    calls = {"n": 0}

    class FakeMNIST:
        def __init__(self, root, train, download, **kwargs):
            calls["n"] += 1
            assert download is True
            n = 200 if train else 20
            self.data = rng.randint(0, 256, size=(n, 28, 28), dtype=np.uint8)
            self.targets = np.arange(n) % 10

    monkeypatch.setattr(torchvision.datasets, "MNIST", FakeMNIST)
    monkeypatch.setattr(
        bdata, "split_cache_path", lambda name, root, seed: tmp_path / f"{name}_{seed}.npz"
    )
    result = make_staged_datasets("mnist", root=str(tmp_path), seed=0)
    assert calls["n"] == 2
    assert result["search"].input_shape == (1, 28, 28)
    assert result["final"].training_examples.shape == (200, 1, 28, 28)
    assert result["final"].testing_examples.shape == (20, 1, 28, 28)
    assert result["search"].training_examples.shape[1:] == (1, 28, 28)
    assert result["search"].testing_labels.shape == (20,)
    assert (tmp_path / "mnist_0.npz").exists()
    with np.load(tmp_path / "mnist_0.npz") as cached:
        assert "search_train_idx" in cached and "val_idx" in cached


def test_make_staged_datasets_cifar_and_svhn_shapes(monkeypatch, tmp_path):
    rng = np.random.RandomState(1)

    class FakeCIFAR10:
        def __init__(self, root, train, download, **kwargs):
            assert download is True
            n = 100 if train else 10
            self.data = rng.randint(0, 256, size=(n, 32, 32, 3), dtype=np.uint8)
            self.targets = list(np.arange(n) % 10)

    class FakeSVHN:
        def __init__(self, root, split, download, **kwargs):
            assert download is True
            n = 100 if split == "train" else 10
            self.data = rng.randint(0, 256, size=(n, 32, 32, 3), dtype=np.uint8)
            self.labels = list(np.arange(n) % 10)

    monkeypatch.setattr(torchvision.datasets, "CIFAR10", FakeCIFAR10)
    monkeypatch.setattr(torchvision.datasets, "SVHN", FakeSVHN)
    monkeypatch.setattr(
        bdata, "split_cache_path", lambda name, root, seed: tmp_path / f"{name}_{seed}.npz"
    )

    cifar = make_staged_datasets("cifar10", root=str(tmp_path), seed=0)
    assert cifar["search"].input_shape == (3, 32, 32)
    assert cifar["final"].training_examples.shape == (100, 3, 32, 32)
    assert cifar["final"].testing_examples.shape == (10, 3, 32, 32)

    svhn = make_staged_datasets("svhn", root=str(tmp_path), seed=0)
    assert svhn["search"].input_shape == (3, 32, 32)
    assert svhn["final"].training_examples.shape == (100, 3, 32, 32)
    assert svhn["final"].testing_examples.shape == (10, 3, 32, 32)
    assert np.array_equal(svhn["final"].testing_labels, np.arange(10) % 10)


def test_make_staged_datasets_rejects_unknown_name():
    try:
        make_staged_datasets("not_a_dataset", root="./data", seed=0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown dataset")


def test_backend_train_model_seed_is_deterministic():
    from deepswarm.model import PyTorchBackend, DynamicNet

    rng = np.random.RandomState(0)
    ds = StagedDataset(
        training_examples=rng.rand(8, 1, 8, 8).astype('float32'),
        training_labels=np.array([0, 1] * 4, dtype=np.int64),
        validation_examples=rng.rand(4, 1, 8, 8).astype('float32'),
        validation_labels=np.array([0, 1] * 2, dtype=np.int64),
        testing_examples=rng.rand(4, 1, 8, 8).astype('float32'),
        testing_labels=np.array([0, 1] * 2, dtype=np.int64),
        input_shape=(1, 8, 8),
    )
    topo = [
        {'type': 'conv2d', 'filters': 4, 'kernel_size': 3, 'activation': 'relu'},
        {'type': 'flatten'}, {'type': 'dense', 'units': 4, 'activation': 'relu'},
    ]
    backend = PyTorchBackend()
    import torch

    torch.manual_seed(123)
    model_a = DynamicNet(topo, (1, 8, 8), 2)
    backend.train_model(model_a, ds, 4, 1, learning_rate=1e-3, seed=5)
    torch.manual_seed(123)
    model_b = DynamicNet(topo, (1, 8, 8), 2)
    backend.train_model(model_b, ds, 4, 1, learning_rate=1e-3, seed=5)
    for pa, pb in zip(model_a.parameters(), model_b.parameters()):
        assert torch.allclose(pa, pb)
