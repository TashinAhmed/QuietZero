# run_search_cifar10_aco.py

import yaml
import os
import numpy as np
from torchvision import datasets, transforms

from deepswarm.deepswarm import DeepSwarm
from deepswarm.model import PyTorchBackend
from deepswarm.aco import AntColony # Explicitly import ACO

class Dataset:
    pass

def load_cifar10_dataset():
    """Loads the CIFAR-10 dataset and prepares it."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # CIFAR-10 specific normalization
    ])
    
    data_dir = './data_cifar10' # Separate data directory
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    train_set = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    test_set = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)

    # CIFAR-10 images are (H, W, C) -> (32, 32, 3)
    # PyTorch expects (C, H, W)
    X_train = train_set.data.transpose((0, 3, 1, 2)).astype(np.float32) / 255.0 # (N, 3, 32, 32)
    y_train = np.array(train_set.targets)
    X_test = test_set.data.transpose((0, 3, 1, 2)).astype(np.float32) / 255.0 # (N, 3, 32, 32)
    y_test = np.array(test_set.targets)

    dataset = Dataset()
    dataset.training_examples = X_train
    dataset.training_labels = y_train
    dataset.testing_examples = X_test
    dataset.testing_labels = y_test
    
    return dataset

if __name__ == '__main__':
    dataset = load_cifar10_dataset()
    print("CIFAR-10 dataset loaded.")

    settings_path = 'settings/cifar10_default.yaml' # Using CIFAR-10 specific settings
    if not os.path.exists('settings'): os.makedirs('settings')
    if not os.path.exists(settings_path):
        # This block ensures cifar10_default.yaml exists for this script
        cifar10_settings_content = """
aco:
  ant_count: 5
  max_iterations: 10
  alpha: 1.0
  beta: 1.0
  rho: 0.1
  q: 1.0
  search_space:
    conv2d:
      filters: [32, 64, 128]
      kernel_size: [3, 5]
      activation: ['relu']
    pool2d:
      pool_size: [2]
    dense:
      units: [128, 256, 512]
      activation: ['relu', 'softmax']
training:
  batch_size: 128
  epochs: 5
"""
        with open(settings_path, 'w') as f:
            f.write(cifar10_settings_content)


    with open(settings_path, 'r') as f:
        settings = yaml.safe_load(f)

    backend = PyTorchBackend()
    optimizer = AntColony(settings=settings['aco']) # Use AntColony optimizer

    deepswarm = DeepSwarm(backend=backend, optimizer=optimizer, settings=settings)

    best_topology, best_reward = deepswarm.find_architecture(dataset)

    print("\nSearch complete!")
    print(f"Best reward (accuracy): {best_reward:.2f}%")
    print("Best topology found:")
    for layer in best_topology:
        print(layer)