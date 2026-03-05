#!/usr/bin/env python3
"""
Comprehensive Experiment Runner for QuietZero Research Validation.

This script runs all swarm intelligence algorithms on standard datasets
(MNIST, Fashion-MNIST, CIFAR-10) and collects performance metrics for
comparison and thesis documentation.

Usage:
    python experiments/run_experiments.py --dataset mnist --algorithm all
    python experiments/run_experiments.py --dataset all --algorithm pso
    python experiments/run_experiments.py --all
"""

import os
import sys
import json
import time
import argparse
import datetime
from typing import Dict, List, Any, Tuple
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

from deepswarm import DeepSwarm, PyTorchBackend
from deepswarm.aco import AntColony
from deepswarm.pso import ParticleSwarm
from deepswarm.abc import ArtificialBeeColony
from deepswarm.gwo import GreyWolfOptimizer as GreyWolf
from deepswarm.woa import WhaleOptimization
from deepswarm.cs import CuckooSearch
from deepswarm.fa import FireflyAlgorithm
from deepswarm.ba import BatAlgorithm
from deepswarm.mfo import MothFlameOptimizer as MothFlameOptimization


# ============================================================================
# Dataset Loading
# ============================================================================

def load_mnist(data_dir: str = './data', subset_size: int = None) -> Any:
    """Load MNIST dataset."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = torchvision.datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform
    )
    
    class Dataset:
        def __init__(self, train, test, subset_size=None):
            if subset_size:
                indices = np.random.choice(len(train), subset_size, replace=False)
                self.training_examples = train.data[indices].numpy().astype('float32') / 255.0
                self.training_examples = self.training_examples.reshape(-1, 1, 28, 28)
                self.training_labels = train.targets[indices].numpy()
            else:
                self.training_examples = train.data.numpy().astype('float32') / 255.0
                self.training_examples = self.training_examples.reshape(-1, 1, 28, 28)
                self.training_labels = train.targets.numpy()
            
            self.testing_examples = test.data.numpy().astype('float32') / 255.0
            self.testing_examples = self.testing_examples.reshape(-1, 1, 28, 28)
            self.testing_labels = test.targets.numpy()
    
    return Dataset(train_dataset, test_dataset, subset_size)


def load_fashion_mnist(data_dir: str = './data', subset_size: int = None) -> Any:
    """Load Fashion-MNIST dataset."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])
    
    train_dataset = torchvision.datasets.FashionMNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.FashionMNIST(
        root=data_dir, train=False, download=True, transform=transform
    )
    
    class Dataset:
        def __init__(self, train, test, subset_size=None):
            if subset_size:
                indices = np.random.choice(len(train), subset_size, replace=False)
                self.training_examples = train.data[indices].numpy().astype('float32') / 255.0
                self.training_examples = self.training_examples.reshape(-1, 1, 28, 28)
                self.training_labels = train.targets[indices].numpy()
            else:
                self.training_examples = train.data.numpy().astype('float32') / 255.0
                self.training_examples = self.training_examples.reshape(-1, 1, 28, 28)
                self.training_labels = train.targets.numpy()
            
            self.testing_examples = test.data.numpy().astype('float32') / 255.0
            self.testing_examples = self.testing_examples.reshape(-1, 1, 28, 28)
            self.testing_labels = test.targets.numpy()
    
    return Dataset(train_dataset, test_dataset, subset_size)


def load_cifar10(data_dir: str = './data', subset_size: int = None) -> Any:
    """Load CIFAR-10 dataset."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    
    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform
    )
    
    class Dataset:
        def __init__(self, train, test, subset_size=None):
            if subset_size:
                indices = np.random.choice(len(train), subset_size, replace=False)
                self.training_examples = train.data[indices].astype('float32') / 255.0
                self.training_examples = self.training_examples.transpose(0, 3, 1, 2)
                self.training_labels = np.array(train.targets)[indices]
            else:
                self.training_examples = train.data.astype('float32') / 255.0
                self.training_examples = self.training_examples.transpose(0, 3, 1, 2)
                self.training_labels = np.array(train.targets)
            
            self.testing_examples = test.data.astype('float32') / 255.0
            self.testing_examples = self.testing_examples.transpose(0, 3, 1, 2)
            self.testing_labels = np.array(test.targets)
    
    return Dataset(train_dataset, test_dataset, subset_size)


# ============================================================================
# Search Space Definitions
# ============================================================================

def get_search_space(dataset_name: str) -> Dict[str, Any]:
    """Get search space configuration based on dataset."""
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
    elif dataset_name == 'cifar10':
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
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


# ============================================================================
# Optimizer Factory
# ============================================================================

def create_optimizer(algorithm: str, search_space: Dict, max_evaluations: int = 50) -> Any:
    """Create optimizer instance based on algorithm name."""
    pop_size = 10
    max_iter = max(1, max_evaluations // pop_size)
    
    settings = {
        'search_space': search_space,
        'max_iterations': max_iter,
    }
    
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
        'gwo': GreyWolf,
        'woa': WhaleOptimization,
        'cs': CuckooSearch,
        'fa': FireflyAlgorithm,
        'ba': BatAlgorithm,
        'mfo': MothFlameOptimization,
    }
    
    return optimizer_classes[algorithm](settings)


# ============================================================================
# Experiment Runner
# ============================================================================

class ExperimentRunner:
    """Runs experiments and collects results."""
    
    def __init__(self, output_dir: str = './experiments/results'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.results = []
    
    def run_single_experiment(
        self,
        dataset_name: str,
        algorithm: str,
        max_evaluations: int = 50,
        epochs: int = 5,
        subset_size: int = None
    ) -> Dict[str, Any]:
        """Run a single experiment."""
        print(f"\n{'='*60}")
        print(f"Running: {algorithm.upper()} on {dataset_name.upper()}")
        print(f"{'='*60}")
        
        # Load dataset
        print("Loading dataset...")
        if dataset_name == 'mnist':
            dataset = load_mnist(subset_size=subset_size)
        elif dataset_name == 'fashion_mnist':
            dataset = load_fashion_mnist(subset_size=subset_size)
        elif dataset_name == 'cifar10':
            dataset = load_cifar10(subset_size=subset_size)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        # Get search space
        search_space = get_search_space(dataset_name)
        
        # Create optimizer
        optimizer = create_optimizer(algorithm, search_space, max_evaluations)
        
        # Create backend
        backend = PyTorchBackend()
        
        # Settings
        settings = {
            'training': {
                'batch_size': 128,
                'epochs': epochs
            }
        }
        
        # Create DeepSwarm
        deepswarm = DeepSwarm(
            backend=backend,
            optimizer=optimizer,
            settings=settings,
            log_dir=f'./experiments/logs/{dataset_name}_{algorithm}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
        )
        
        # Run search
        start_time = time.time()
        best_topology, best_reward = deepswarm.find_architecture(dataset)
        end_time = time.time()
        
        # Collect results
        result = {
            'dataset': dataset_name,
            'algorithm': algorithm,
            'max_evaluations': max_evaluations,
            'epochs': epochs,
            'best_reward': float(best_reward),
            'best_topology': best_topology,
            'total_time': end_time - start_time,
            'time_per_evaluation': (end_time - start_time) / max_evaluations,
            'timestamp': datetime.datetime.now().isoformat(),
            'convergence_history': getattr(optimizer, 'reward_history', [])
        }
        
        self.results.append(result)
        return result
    
    def run_all_algorithms(
        self,
        dataset_name: str,
        algorithms: List[str] = None,
        max_evaluations: int = 50,
        epochs: int = 5,
        subset_size: int = None
    ) -> List[Dict[str, Any]]:
        """Run all algorithms on a single dataset."""
        if algorithms is None:
            algorithms = ['aco', 'pso', 'abc', 'gwo', 'woa', 'cs', 'fa', 'ba', 'mfo']
        
        results = []
        for algo in algorithms:
            try:
                result = self.run_single_experiment(
                    dataset_name=dataset_name,
                    algorithm=algo,
                    max_evaluations=max_evaluations,
                    epochs=epochs,
                    subset_size=subset_size
                )
                results.append(result)
            except Exception as e:
                print(f"Error running {algo} on {dataset_name}: {e}")
                results.append({
                    'dataset': dataset_name,
                    'algorithm': algo,
                    'error': str(e)
                })
        
        return results
    
    def save_results(self, filename: str = None):
        """Save all results to JSON file."""
        if filename is None:
            filename = f'results_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        print(f"Results saved to: {filepath}")
        return filepath
    
    def generate_comparison_table(self) -> str:
        """Generate a comparison table of all results."""
        if not self.results:
            return "No results to compare."
        
        # Group by dataset
        datasets = {}
        for r in self.results:
            if 'error' not in r:
                ds = r['dataset']
                if ds not in datasets:
                    datasets[ds] = []
                datasets[ds].append(r)
        
        table = "\n# Algorithm Comparison Results\n\n"
        
        for dataset, results in datasets.items():
            table += f"## {dataset.upper()}\n\n"
            table += "| Algorithm | Best Accuracy (%) | Total Time (s) | Time/Eval (s) |\n"
            table += "|-----------|-------------------|----------------|---------------|\n"
            
            # Sort by best reward
            sorted_results = sorted(results, key=lambda x: x['best_reward'], reverse=True)
            
            for r in sorted_results:
                table += f"| {r['algorithm'].upper()} | {r['best_reward']:.2f} | {r['total_time']:.1f} | {r['time_per_evaluation']:.2f} |\n"
            
            table += "\n"
        
        return table


# ============================================================================
# Visualization
# ============================================================================

def create_visualizations(results_file: str, output_dir: str = './experiments/figures'):
    """Create comparison visualizations from results file."""
    import matplotlib.pyplot as plt
    
    os.makedirs(output_dir, exist_ok=True)
    
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    # Filter out errors
    valid_results = [r for r in results if 'error' not in r]
    
    if not valid_results:
        print("No valid results to visualize.")
        return
    
    # Group by dataset
    datasets = {}
    for r in valid_results:
        ds = r['dataset']
        if ds not in datasets:
            datasets[ds] = []
        datasets[ds].append(r)
    
    # 1. Bar chart comparison for each dataset
    for dataset, data in datasets.items():
        plt.figure(figsize=(12, 6))
        
        algorithms = [d['algorithm'].upper() for d in data]
        accuracies = [d['best_reward'] for d in data]
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(algorithms)))
        
        bars = plt.bar(algorithms, accuracies, color=colors)
        plt.xlabel('Algorithm')
        plt.ylabel('Best Accuracy (%)')
        plt.title(f'Algorithm Comparison on {dataset.upper()}')
        plt.ylim(0, 100)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{acc:.1f}%', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{dataset}_comparison.png'), dpi=150)
        plt.close()
    
    # 2. Convergence plot
    for dataset, data in datasets.items():
        plt.figure(figsize=(12, 6))
        
        for d in data:
            if 'convergence_history' in d and d['convergence_history']:
                history = d['convergence_history']
                plt.plot(range(1, len(history) + 1), history, label=d['algorithm'].upper())
        
        plt.xlabel('Evaluation')
        plt.ylabel('Best Reward (%)')
        plt.title(f'Convergence Comparison on {dataset.upper()}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{dataset}_convergence.png'), dpi=150)
        plt.close()
    
    # 3. Heatmap of all results
    if len(datasets) > 1:
        unique_algorithms = sorted(set(r['algorithm'] for r in valid_results))
        unique_datasets = sorted(datasets.keys())
        
        matrix = np.zeros((len(unique_algorithms), len(unique_datasets)))
        
        for r in valid_results:
            i = unique_algorithms.index(r['algorithm'])
            j = unique_datasets.index(r['dataset'])
            matrix[i, j] = r['best_reward']
        
        plt.figure(figsize=(10, 8))
        im = plt.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=70, vmax=100)
        
        plt.xticks(range(len(unique_datasets)), [d.upper() for d in unique_datasets])
        plt.yticks(range(len(unique_algorithms)), [a.upper() for a in unique_algorithms])
        
        # Add value annotations
        for i in range(len(unique_algorithms)):
            for j in range(len(unique_datasets)):
                text = plt.text(j, i, f'{matrix[i, j]:.1f}',
                               ha='center', va='center', color='black')
        
        plt.colorbar(im, label='Accuracy (%)')
        plt.title('Algorithm Performance Across Datasets')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'all_datasets_heatmap.png'), dpi=150)
        plt.close()
    
    print(f"Visualizations saved to: {output_dir}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Run QuietZero experiments')
    parser.add_argument('--dataset', type=str, default='mnist',
                       choices=['mnist', 'fashion_mnist', 'cifar10', 'all'],
                       help='Dataset to use')
    parser.add_argument('--algorithm', type=str, default='pso',
                       choices=['aco', 'pso', 'abc', 'gwo', 'woa', 'cs', 'fa', 'ba', 'mfo', 'all'],
                       help='Algorithm to use')
    parser.add_argument('--all', action='store_true', help='Run all algorithms on all datasets')
    parser.add_argument('--max-evaluations', type=int, default=50, help='Maximum evaluations')
    parser.add_argument('--epochs', type=int, default=5, help='Training epochs')
    parser.add_argument('--subset', type=int, default=None, help='Use subset of training data')
    parser.add_argument('--visualize', type=str, default=None, help='Visualize results from JSON file')
    
    args = parser.parse_args()
    
    # Visualization mode
    if args.visualize:
        create_visualizations(args.visualize)
        return
    
    # Initialize runner
    runner = ExperimentRunner()
    
    # Determine datasets and algorithms
    if args.all:
        datasets = ['mnist', 'fashion_mnist', 'cifar10']
        algorithms = ['aco', 'pso', 'abc', 'gwo', 'woa', 'cs', 'fa', 'ba', 'mfo']
    else:
        datasets = [args.dataset] if args.dataset != 'all' else ['mnist', 'fashion_mnist', 'cifar10']
        algorithms = [args.algorithm] if args.algorithm != 'all' else ['aco', 'pso', 'abc', 'gwo', 'woa', 'cs', 'fa', 'ba', 'mfo']
    
    # Run experiments
    for dataset in datasets:
        print(f"\n{'#'*60}")
        print(f"# Dataset: {dataset.upper()}")
        print(f"{'#'*60}")
        
        runner.run_all_algorithms(
            dataset_name=dataset,
            algorithms=algorithms,
            max_evaluations=args.max_evaluations,
            epochs=args.epochs,
            subset_size=args.subset
        )
    
    # Save results
    results_file = runner.save_results()
    
    # Print comparison table
    print("\n" + runner.generate_comparison_table())
    
    # Create visualizations
    create_visualizations(results_file)


if __name__ == '__main__':
    main()