import yaml
import os
import numpy as np
from torchvision import datasets, transforms

from deepswarm.deepswarm import DeepSwarm
from deepswarm.model import PyTorchBackend
from deepswarm.abc import ArtificialBeeColony

class Dataset:
    pass

def load_mnist_dataset():
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    data_dir = './data'
    if not os.path.exists(data_dir): os.makedirs(data_dir)
    train_set = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)
    X_train = train_set.data.numpy().reshape(-1, 1, 28, 28) / 255.0
    y_train = train_set.targets.numpy()
    X_test = test_set.data.numpy().reshape(-1, 1, 28, 28) / 255.0
    y_test = test_set.targets.numpy()
    dataset = Dataset()
    dataset.training_examples = X_train
    dataset.training_labels = y_train
    dataset.testing_examples = X_test
    dataset.testing_labels = y_test
    return dataset

if __name__ == '__main__':
    settings_path = 'settings/abc.yaml'
    with open(settings_path, 'r') as f:
        settings = yaml.safe_load(f)
    dataset = load_mnist_dataset()
    print("MNIST dataset loaded.")
    backend = PyTorchBackend()
    optimizer = ArtificialBeeColony(settings=settings['abc'])
    deepswarm = DeepSwarm(backend=backend, optimizer=optimizer, settings=settings)
    best_topology, best_reward = deepswarm.find_architecture(dataset)
    print("\nSearch complete!")
    print(f"Best reward (accuracy): {best_reward:.2f}%")
    print("Best topology found:")
    for layer in best_topology:
        print(layer)