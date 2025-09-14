import sys
import os
import yaml
from torchvision import datasets, transforms
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from deepswarm.deepswarm import DeepSwarm
from deepswarm.backends.pytorch_backend import PyTorchBackend

class Dataset:
    pass

def load_mnist_dataset():
    """Loads the MNIST dataset and prepares it for the backend."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_set = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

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
    settings_path = os.path.join(os.path.dirname(__file__), '../settings/default.yaml')
    with open(settings_path, 'r') as f:
        settings = yaml.safe_load(f)

    dataset = load_mnist_dataset()
    print("MNIST dataset loaded.")

    backend = PyTorchBackend()
    deepswarm = DeepSwarm(backend=backend, settings=settings)
    best_topology, best_reward = deepswarm.find_architecture(dataset)

    print("\nSearch complete!")
    print(f"Best reward (accuracy): {best_reward:.2f}%")
    print("Best topology found:")
    for layer in best_topology:
        print(layer)