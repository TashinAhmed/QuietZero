#!/usr/bin/env python3
"""
QuietZero MNIST Tutorial
========================

This tutorial demonstrates how to use QuietZero for neural architecture search
on the MNIST dataset using different swarm intelligence algorithms.

Topics covered:
1. Setting up the dataset
2. Configuring the search space
3. Running ACO, PSO, and other algorithms
4. Comparing results
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# QuietZero imports
from deepswarm import DeepSwarm, PyTorchBackend
from deepswarm.aco import AntColony
from deepswarm.pso import ParticleSwarm
from deepswarm.abc import ArtificialBeeColony

# =============================================================================
# 1. Dataset Setup
# =============================================================================

def load_mnist(batch_size=64, data_dir='./data'):
    """
    Load MNIST dataset with train/test split.
    
    Args:
        batch_size: Batch size for data loaders
        data_dir: Directory to store MNIST data
        
    Returns:
        train_loader, test_loader
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST(
        data_dir, train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        data_dir, train=False, transform=transform
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )
    
    return train_loader, test_loader


# =============================================================================
# 2. Search Space Configuration
# =============================================================================

def get_search_space():
    """
    Define the neural architecture search space.
    
    Returns:
        Dictionary defining searchable parameters
    """
    search_space = {
        'conv2d': {
            'filters': [16, 32, 64],
            'kernel_size': [3, 5],
            'activation': ['relu', 'tanh'],
        },
        'pool2d': {
            'type': ['max', 'avg'],
            'size': [2],
        },
        'dense': {
            'units': [64, 128, 256],
            'activation': ['relu', 'tanh'],
        },
        'dropout': {
            'rate': [0.25, 0.5],
        },
    }
    return search_space


# =============================================================================
# 3. Optimizer Configurations
# =============================================================================

def get_aco_settings():
    """Get Ant Colony Optimization settings."""
    return {
        'ant_count': 5,
        'max_iterations': 3,
        'rho': 0.1,
        'alpha': 1.0,
        'beta': 2.0,
        'search_space': get_search_space(),
    }


def get_pso_settings():
    """Get Particle Swarm Optimization settings."""
    return {
        'swarm_size': 5,
        'max_iterations': 3,
        'w': 0.7,
        'c1': 1.5,
        'c2': 1.5,
        'search_space': get_search_space(),
    }


def get_abc_settings():
    """Get Artificial Bee Colony settings."""
    return {
        'colony_size': 5,
        'max_iterations': 3,
        'limit': 5,
        'search_space': get_search_space(),
    }


# =============================================================================
# 4. Training and Evaluation Functions
# =============================================================================

def train_model(model, train_loader, epochs=3, lr=0.001):
    """
    Train a model on the training set.
    
    Args:
        model: PyTorch model to train
        train_loader: Training data loader
        epochs: Number of training epochs
        lr: Learning rate
        
    Returns:
        Trained model
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        print(f'  Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}')
    
    return model


def evaluate_model(model, test_loader):
    """
    Evaluate model accuracy on test set.
    
    Args:
        model: Trained PyTorch model
        test_loader: Test data loader
        
    Returns:
        Accuracy as a percentage
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    accuracy = 100 * correct / total
    return accuracy


# =============================================================================
# 5. Main Tutorial Function
# =============================================================================

def run_tutorial():
    """
    Run the complete tutorial comparing different swarm algorithms.
    """
    print("=" * 60)
    print("QuietZero MNIST Tutorial")
    print("=" * 60)
    
    # Load data
    print("\n[1] Loading MNIST dataset...")
    train_loader, test_loader = load_mnist(batch_size=64)
    print(f"    Training samples: {len(train_loader.dataset)}")
    print(f"    Test samples: {len(test_loader.dataset)}")
    
    # Define algorithms to compare
    algorithms = [
        ('Ant Colony Optimization', AntColony, get_aco_settings),
        ('Particle Swarm Optimization', ParticleSwarm, get_pso_settings),
        ('Artificial Bee Colony', ArtificialBeeColony, get_abc_settings),
    ]
    
    results = []
    
    for name, optimizer_class, settings_fn in algorithms:
        print(f"\n[2] Running {name}...")
        print("-" * 40)
        
        settings = settings_fn()
        optimizer = optimizer_class(settings=settings)
        
        # Create backend
        backend = PyTorchBackend(
            input_shape=(1, 28, 28),
            num_classes=10
        )
        
        # Create DeepSwarm
        deepswarm = DeepSwarm(
            backend=backend,
            optimizer=optimizer,
            settings=settings
        )
        
        # Simple architecture search simulation
        print(f"  Starting architecture search...")
        
        best_reward = 0
        best_topology = None
        iteration = 0
        
        while not optimizer.is_finished():
            agent_id, topology, state = optimizer.generate_topology()
            
            # Build and train model
            try:
                model = backend.build_model(topology)
                trained_model = train_model(model, train_loader, epochs=2)
                reward = evaluate_model(trained_model, test_loader)
                
                print(f"  Iteration {iteration+1}, Agent {agent_id}: {reward:.2f}%")
                
                if reward > best_reward:
                    best_reward = reward
                    best_topology = topology
                    
            except Exception as e:
                print(f"  Iteration {iteration+1}, Agent {agent_id}: Failed - {str(e)[:50]}")
                reward = 0
            
            optimizer.update(agent_id, reward, state)
            iteration += 1
        
        results.append({
            'algorithm': name,
            'best_reward': best_reward,
            'best_topology': best_topology
        })
        
        print(f"\n  Best accuracy: {best_reward:.2f}%")
    
    # Print summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"{'Algorithm':<35} {'Best Accuracy':<15}")
    print("-" * 50)
    
    for result in results:
        print(f"{result['algorithm']:<35} {result['best_reward']:.2f}%")
    
    # Find best overall
    best = max(results, key=lambda x: x['best_reward'])
    print("\n" + "*" * 50)
    print(f"Best overall: {best['algorithm']} with {best['best_reward']:.2f}%")
    print("*" * 50)


# =============================================================================
# 6. Individual Algorithm Examples
# =============================================================================

def example_single_algorithm():
    """
    Example of using a single algorithm for architecture search.
    """
    print("\nSingle Algorithm Example: ACO")
    print("=" * 40)
    
    # Setup
    train_loader, test_loader = load_mnist(batch_size=64)
    
    settings = get_aco_settings()
    optimizer = AntColony(settings=settings)
    backend = PyTorchBackend(input_shape=(1, 28, 28), num_classes=10)
    
    # Run search
    best_topology = None
    best_reward = 0
    
    while not optimizer.is_finished():
        agent_id, topology, state = optimizer.generate_topology()
        
        try:
            model = backend.build_model(topology)
            trained_model = train_model(model, train_loader, epochs=1)
            reward = evaluate_model(trained_model, test_loader)
            
            if reward > best_reward:
                best_reward = reward
                best_topology = topology
                print(f"New best: {reward:.2f}%")
        except:
            reward = 0
        
        optimizer.update(agent_id, reward, state)
    
    print(f"\nFinal best accuracy: {best_reward:.2f}%")
    print(f"Best topology: {best_topology}")
    
    return best_topology, best_reward


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='QuietZero MNIST Tutorial')
    parser.add_argument('--single', action='store_true',
                       help='Run single algorithm example instead of comparison')
    args = parser.parse_args()
    
    if args.single:
        example_single_algorithm()
    else:
        run_tutorial()