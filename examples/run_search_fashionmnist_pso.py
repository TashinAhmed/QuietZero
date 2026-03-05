# run_search_fashionmnist_pso.py

import yaml
import os
import numpy as np
from torchvision import datasets, transforms

from deepswarm.deepswarm import DeepSwarm
from deepswarm.model import PyTorchBackend
from deepswarm.pso import ParticleSwarm # Explicitly import PSO

class Dataset:
    pass

def load_fashion_mnist_dataset():
    """Loads the Fashion MNIST dataset and prepares it."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    data_dir = './data_fashionmnist' # Separate data directory
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    train_set = datasets.FashionMNIST(root=data_dir, train=True, download=True, transform=transform)
    test_set = datasets.FashionMNIST(root=data_dir, train=False, download=True, transform=transform)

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
    dataset = load_fashion_mnist_dataset()
    print("Fashion MNIST dataset loaded.")

    settings_path = 'settings/pso.yaml' # Using the same PSO settings
    if not os.path.exists('settings'): os.makedirs('settings')
    if not os.path.exists(settings_path):
        # This block ensures pso.yaml exists for this script
        pso_settings_content = """
pso:
  swarm_size: 10
  max_iterations: 5
  inertia: 0.7
  cognition: 1.5
  social: 1.5
  search_space:
    conv2d:
      filters: [16, 32, 64]
      kernel_size: [3, 5]
    pool2d:
      pool_size: [2]
    dense:
      units: [64, 128, 256]

training:
  batch_size: 128
  epochs: 5
"""
        with open(settings_path, 'w') as f:
            f.write(pso_settings_content)

    with open(settings_path, 'r') as f:
        settings = yaml.safe_load(f)

    backend = PyTorchBackend()
    optimizer = ParticleSwarm(settings=settings['pso']) # Use ParticleSwarm optimizer

    deepswarm = DeepSwarm(backend=backend, optimizer=optimizer, settings=settings)

    best_topology, best_reward = deepswarm.find_architecture(dataset)

    print("\nSearch complete!")
    print(f"Best reward (accuracy): {best_reward:.2f}%")
    print("Best topology found:")
    for layer in best_topology:
        print(layer)