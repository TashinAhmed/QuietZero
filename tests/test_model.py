import numpy as np
import pytest
import torch
from deepswarm.model import DynamicNet, PyTorchBackend

CONV = {'type': 'conv2d', 'filters': 8, 'kernel_size': 3, 'activation': 'relu'}
POOL = {'type': 'pool2d', 'pool_type': 'max', 'pool_size': 2}
FLAT = {'type': 'flatten'}
DENSE = {'type': 'dense', 'units': 16, 'activation': 'relu'}


def _modules(model, kind):
    return [m for m in model.layers if isinstance(m, kind)]


@pytest.mark.parametrize("act,cls", [('relu', torch.nn.ReLU), ('tanh', torch.nn.Tanh),
                                     ('leaky_relu', torch.nn.LeakyReLU)])
def test_conv_and_dense_activations(act, cls):
    topo = [dict(CONV, activation=act), POOL, FLAT, dict(DENSE, activation=act)]
    model = DynamicNet(topo, (1, 28, 28), 10)
    kinds = [type(m) for m in model.layers]
    # 2 activations total: after conv and after dense
    assert kinds.count(cls) == 2


@pytest.mark.parametrize("ptype,cls", [('max', torch.nn.MaxPool2d), ('avg', torch.nn.AvgPool2d)])
def test_pooling_honored(ptype, cls):
    topo = [CONV, dict(POOL, pool_type=ptype), FLAT, DENSE]
    model = DynamicNet(topo, (1, 28, 28), 10)
    assert len(_modules(model, cls)) == 1
    assert not _modules(model, torch.nn.Identity)


def test_s1_topology_forward_shape_and_independent_convs():
    topo = [
        {'type': 'conv2d', 'filters': 8, 'kernel_size': 3, 'activation': 'relu'},
        {'type': 'pool2d', 'pool_type': 'max', 'pool_size': 2},
        {'type': 'conv2d', 'filters': 16, 'kernel_size': 5, 'activation': 'tanh'},
        {'type': 'pool2d', 'pool_type': 'avg', 'pool_size': 2},
        {'type': 'flatten'},
        {'type': 'dense', 'units': 32, 'activation': 'relu'},
        {'type': 'dense', 'units': 64, 'activation': 'tanh'},
    ]
    model = DynamicNet(topo, (1, 28, 28), 10)
    out = model(torch.zeros(2, 1, 28, 28))
    assert out.shape == (2, 10)


def test_unknown_activation_raises():
    with pytest.raises(ValueError):
        DynamicNet([dict(CONV, activation='gelu'), FLAT, DENSE], (1, 28, 28), 10)


def test_dropout_and_dense_auto_flatten_and_legacy_pool():
    topo = [
        CONV,
        {'type': 'max', 'pool_size': 2},
        {'type': 'dense', 'units': 8},
        {'type': 'dropout', 'rate': 0.25},
    ]
    model = DynamicNet(topo, (1, 8, 8), 2)
    assert len(_modules(model, torch.nn.Flatten)) == 1
    assert len(_modules(model, torch.nn.Dropout)) == 1
    assert _modules(model, torch.nn.Dropout)[0].p == 0.25
    assert len(_modules(model, torch.nn.ReLU)) == 2
    assert model(torch.zeros(2, 1, 8, 8)).shape == (2, 2)


class _SyntheticDataset:
    def __init__(self):
        rng = np.random.RandomState(0)
        self.training_examples = rng.rand(8, 1, 8, 8).astype('float32')
        self.training_labels = np.array([0, 1] * 4)
        self.validation_examples = rng.rand(4, 1, 8, 8).astype('float32')
        self.validation_labels = np.array([0, 1] * 2)
        self.testing_examples = rng.rand(4, 1, 8, 8).astype('float32')
        self.testing_labels = np.array([0, 1] * 2)


def test_backend_train_and_evaluate_validation_split():
    dataset = _SyntheticDataset()
    topo = [CONV, POOL, FLAT, DENSE]
    backend = PyTorchBackend()
    model = backend.create_model(topo, (1, 8, 8), 2)
    backend.train_model(model, dataset, batch_size=4, epochs=1,
                        learning_rate=1e-3, augment=False)
    accuracy = backend.evaluate_model(model, dataset, batch_size=4, split="validation")
    assert 0.0 <= accuracy <= 100.0


def test_backend_augment_noop_for_non_cifar_and_invalid_split():
    dataset = _SyntheticDataset()
    model = PyTorchBackend().create_model([CONV, POOL, FLAT, DENSE], (1, 8, 8), 2)
    backend = PyTorchBackend()
    backend.train_model(model, dataset, batch_size=4, epochs=1, augment=True)
    with pytest.raises((AttributeError, ValueError)):
        backend.evaluate_model(model, dataset, batch_size=4, split="bogus")


def test_augment_cifar_shape_is_deterministic_and_in_range():
    x = torch.rand(4, 3, 32, 32)
    torch.manual_seed(0)
    out = PyTorchBackend._augment(x)
    assert out.shape == (4, 3, 32, 32)
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0
    torch.manual_seed(0)
    out2 = PyTorchBackend._augment(x)
    assert torch.equal(out, out2)


def test_augment_noop_returns_same_tensor_for_wrong_shapes():
    single_channel = torch.rand(2, 1, 8, 8)
    assert PyTorchBackend._augment(single_channel) is single_channel
    tiny_channels = torch.rand(2, 3, 8, 8)
    assert PyTorchBackend._augment(tiny_channels) is tiny_channels
    three_dim = torch.rand(3, 32, 32)
    assert PyTorchBackend._augment(three_dim) is three_dim


class _CifarSyntheticDataset:
    def __init__(self):
        rng = np.random.RandomState(1)
        self.training_examples = rng.rand(8, 3, 32, 32).astype('float32')
        self.training_labels = np.array([0, 1] * 4)
        self.validation_examples = rng.rand(4, 3, 32, 32).astype('float32')
        self.validation_labels = np.array([0, 1] * 2)
        self.testing_examples = rng.rand(4, 3, 32, 32).astype('float32')
        self.testing_labels = np.array([0, 1] * 2)


def test_backend_train_with_augment_on_cifar_shape():
    torch.manual_seed(0)
    dataset = _CifarSyntheticDataset()
    topo = [CONV, POOL, CONV, POOL, FLAT, DENSE]
    backend = PyTorchBackend()
    model = backend.create_model(topo, (3, 32, 32), 2)
    backend.train_model(model, dataset, batch_size=4, epochs=1,
                        learning_rate=1e-3, augment=True)
    accuracy = backend.evaluate_model(model, dataset, batch_size=4, split="validation")
    assert 0.0 <= accuracy <= 100.0
