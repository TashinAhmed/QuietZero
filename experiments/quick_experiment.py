#!/usr/bin/env python3
"""
Quick experiment script for QuietZero.
Run a single algorithm on a single dataset for quick testing.

Usage:
    # Quick MNIST test with PSO (uses subset, 10 evaluations)
    python experiments/quick_experiment.py
    
    # Test specific algorithm
    python experiments/quick_experiment.py --algorithm aco
    
    # Test on Fashion-MNIST
    python experiments/quick_experiment.py --dataset fashion_mnist
    
    # Full run (no subset)
    python experiments/quick_experiment.py --full
"""

import os
import sys
import time
import argparse

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np

from deepswarm import DeepSwarm, PyTorchBackend
from deepswarm.aco import AntColony
from deepswarm.pso import ParticleSwarm
from deepswarm.abc import ArtificialBeeColony
from deepswarm.gwo import GreyWolfOptimizer
from deepswarm.woa import WhaleOptimization
from deepswarm.cs import CuckooSearch
from deepswarm.fa import FireflyAlgorithm
from deepswarm.ba import BatAlgorithm
from deepswarm.mfo import MothFlameOptimizer


def load_dataset(name, data_dir='./data', subset_size=None):
    """Load dataset by name."""
    print(f"Loading {name} dataset...")
    
    if name == 'mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_set = torchvision.datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
        test_set = torchvision.datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)
        
        class Dataset:
            pass
        
        dataset = Dataset()
        if subset_size:
            indices = np.random.choice(len(train_set), subset_size, replace=False)
            dataset.training_examples = train_set.data[indices].numpy().astype('float32') / 255.0
            dataset.training_examples = dataset.training_examples.reshape(-1, 1, 28, 28)
            dataset.training_labels = train_set.targets[indices].numpy()
        else:
            dataset.training_examples = train_set.data.numpy().astype('float32') / 255.0
            dataset.training_examples = dataset.training_examples.reshape(-1, 1, 28, 28)
            dataset.training_labels = train_set.targets.numpy()
        
        dataset.testing_examples = test_set.data.numpy().astype('float32') / 255.0
        dataset.testing_examples = dataset.testing_examples.reshape(-1, 1, 28, 28)
        dataset.testing_labels = test_set.targets.numpy()
        
        return dataset
    
    elif name == 'fashion_mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])
        train_set = torchvision.datasets.FashionMNIST(root=data_dir, train=True, download=True, transform=transform)
        test_set = torchvision.datasets.FashionMNIST(root=data_dir, train=False, download=True, transform=transform)
        
        class Dataset:
            pass
        
        dataset = Dataset()
        if subset_size:
            indices = np.random.choice(len(train_set), subset_size, replace=False)
            dataset.training_examples = train_set.data[indices].numpy().astype('float32') / 255.0
            dataset.training_examples = dataset.training_examples.reshape(-1, 1, 28, 28)
            dataset.training_labels = train_set.targets[indices].numpy()
        else:
            dataset.training_examples = train_set.data.numpy().astype('float32') / 255.0
            dataset.training_examples = dataset.training_examples.reshape(-1, 1, 28, 28)
            dataset.training_labels = train_set.targets.numpy()
        
        dataset.testing_examples = test_set.data.numpy().astype('float32') / 255.0
        dataset.testing_examples = dataset.testing_examples.reshape(-1, 1, 28, 28)
        dataset.testing_labels = test_set.targets.numpy()
        
        return dataset
    
    elif name == 'cifar10':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
        ])
        train_set = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
        test_set = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)
        
        class Dataset:
            pass
        
        dataset = Dataset()
        if subset_size:
            indices = np.random.choice(len(train_set), subset_size, replace=False)
            dataset.training_examples = train_set.data[indices].astype('float32') / 255.0
            dataset.training_examples = dataset.training_examples.transpose(0, 3, 1, 2)
            dataset.training_labels = np.array(train_set.targets)[indices]
        else:
            dataset.training_examples = train_set.data.astype('float32') / 255.0
            dataset.training_examples = dataset.training_examples.transpose(0, 3, 1, 2)
            dataset.training_labels = np.array(train_set.targets)
        
        dataset.testing_examples = test_set.data.astype('float32') / 255.0
        dataset.testing_examples = dataset.testing_examples.transpose(0, 3, 1, 2)
        dataset.testing_labels = np.array(test_set.targets)
        
        return dataset
    
    else:
        raise ValueError(f"Unknown dataset: {name}")


def get_search_space(dataset_name):
    """Get search space for dataset."""
    if dataset_name in ['mnist', 'fashion_mnist']:
        return {
            'conv2d': {
                'filters': [16, 32, 64],
                'kernel_size': [3, 5],
                'activation': ['relu', 'tanh']
            },
            'pool2d': {
                'pool_size': [2],
                'type': ['max', 'avg']
            },
            'dense': {
                'units': [64, 128, 256],
                'activation': ['relu', 'tanh']
            },
            'dropout': {
                'rate': [0.25, 0.5]
            }
        }
    else:  # cifar10
        return {
            'conv2d': {
                'filters': [32, 64, 128],
                'kernel_size': [3, 5],
                'activation': ['relu', 'leaky_relu']
            },
            'pool2d': {
                'pool_size': [2],
                'type': ['max', 'avg']
            },
            'dense': {
                'units': [128, 256, 512],
                'activation': ['relu', 'leaky_relu']
            },
            'dropout': {
                'rate': [0.3, 0.5]
            }
        }


def create_optimizer(algorithm, search_space, max_evaluations=50):
    """Create optimizer by name."""
    pop_size = 10
    # Ensure at least 1 iteration
    max_iter = max(1, max_evaluations // pop_size)
    
    settings = {
        'search_space': search_space,
        'max_iterations': max_iter,
    }
    
    # Algorithm-specific settings
    alg_settings = {
        'aco': {'number_of_ants': pop_size, 'max_evaluation': max_evaluations},
        'pso': {'swarm_size': pop_size, 'max_iterations': max_iter},
        'abc': {'colony_size': pop_size, 'max_iterations': max_iter},
        'gwo': {'pack_size': pop_size, 'max_iterations': max_iter},
        'woa': {'population_size': pop_size, 'max_iterations': max_iter},
        'cs': {'population_size': pop_size, 'max_iterations': max_iter},
        'fa': {'population_size': pop_size, 'max_iterations': max_iter},
        'ba': {'population_size': pop_size, 'max_iterations': max_iter},
        'mfo': {'population_size': pop_size, 'max_iterations': max_iter},
    }
    
    if algorithm not in alg_settings:
        raise ValueError(f"Unknown algorithm: {algorithm}. Available: {list(alg_settings.keys())}")
    
    settings.update(alg_settings[algorithm])
    
    optimizer_classes = {
        'aco': AntColony,
        'pso': ParticleSwarm,
        'abc': ArtificialBeeColony,
        'gwo': GreyWolfOptimizer,
        'woa': WhaleOptimization,
        'cs': CuckooSearch,
        'fa': FireflyAlgorithm,
        'ba': BatAlgorithm,
        'mfo': MothFlameOptimizer,
    }
    
    return optimizer_classes[algorithm](settings)


def main():
    parser = argparse.ArgumentParser(description='Quick QuietZero experiment')
    parser.add_argument('--dataset', type=str, default='mnist', 
                        choices=['mnist', 'fashion_mnist', 'cifar10'],
                        help='Dataset to use')
    parser.add_argument('--algorithm', type=str, default='pso',
                        choices=['aco', 'pso', 'abc', 'gwo', 'woa', 'cs', 'fa', 'ba', 'mfo'],
                        help='Algorithm to use')
    parser.add_argument('--max-evaluations', type=int, default=10, help='Maximum evaluations')
    parser.add_argument('--epochs', type=int, default=3, help='Training epochs per evaluation')
    parser.add_argument('--subset', type=int, default=5000, help='Training subset size (for quick testing)')
    parser.add_argument('--full', action='store_true', help='Use full dataset (no subset)')
    
    args = parser.parse_args()
    
    # Load dataset
    subset_size = None if args.full else args.subset
    dataset = load_dataset(args.dataset, subset_size=subset_size)
    
    print(f"  Training samples: {len(dataset.training_labels)}")
    print(f"  Test samples: {len(dataset.testing_labels)}")
    
    # Get search space
    search_space = get_search_space(args.dataset)
    
    # Create optimizer
    optimizer = create_optimizer(args.algorithm, search_space, args.max_evaluations)
    
    # Create backend
    backend = PyTorchBackend()
    
    # Settings
    settings = {
        'training': {
            'batch_size': 128,
            'epochs': args.epochs
        }
    }
    
    # Create DeepSwarm
    deepswarm = DeepSwarm(
        backend=backend,
        optimizer=optimizer,
        settings=settings
    )
    
    # Run search
    print(f"\nRunning {args.algorithm.upper()} on {args.dataset}...")
    print(f"  Max evaluations: {args.max_evaluations}")
    print(f"  Epochs per evaluation: {args.epochs}")
    print("-" * 50)
    
    start_time = time.time()
    best_topology, best_reward = deepswarm.find_architecture(dataset)
    total_time = time.time() - start_time
    
    # Print results
    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)
    print(f"Algorithm: {args.algorithm.upper()}")
    print(f"Dataset: {args.dataset}")
    print(f"Best Accuracy: {best_reward:.2f}%")
    print(f"Total Time: {total_time:.1f}s")
    print(f"Time per evaluation: {total_time / args.max_evaluations:.2f}s")
    print("\nBest Topology:")
    for layer in best_topology:
        print(f"  - {layer}")
    
    return best_reward, best_topology


if __name__ == '__main__':
    main()