"""
Firefly Algorithm (FA) for Neural Architecture Search.
"""

import numpy as np
from typing import Tuple, List, Dict, Any, Optional

from .base import BaseOptimizer
from .encoding import EncodingMixin


class FireflyAlgorithm(EncodingMixin, BaseOptimizer):
    """
    Firefly Algorithm for Neural Architecture Search.
    
    FA is inspired by the flashing behavior of fireflies. The algorithm
    is based on three rules:
    1. All fireflies are unisex and attracted to other fireflies
    2. Attractiveness is proportional to brightness (fitness)
    3. Brightness decreases with distance (light absorption)
    
    Attributes:
        population_size: Number of fireflies
        max_iterations: Maximum number of iterations
        alpha: Randomization parameter (default: 0.2)
        beta0: Attractiveness at r=0 (default: 1.0)
        gamma: Light absorption coefficient (default: 1.0)
        search_space: Dictionary defining the architecture search space
    """
    
    def __init__(self, settings: Dict[str, Any]):
        """
        Initialize the Firefly Algorithm.
        
        Args:
            settings: Dictionary containing:
                - population_size: Number of fireflies (default: 10)
                - max_iterations: Maximum iterations (default: 10)
                - alpha: Randomization parameter (default: 0.2)
                - beta0: Base attractiveness (default: 1.0)
                - gamma: Light absorption coefficient (default: 1.0)
                - search_space: Architecture search space definition
        """
        super().__init__(settings)
        self.population_size = settings.get('population_size', 10)
        self.max_iterations = settings.get('max_iterations', 10)
        self.alpha = settings.get('alpha', 0.2)
        self.beta0 = settings.get('beta0', 1.0)
        self.gamma = settings.get('gamma', 1.0)
        self.search_space = settings.get('search_space', {})
        
        # Internal state
        self.iteration = 0
        self.firefly_i = 0
        self.firefly_j = 0
        self._snapshot_positions = None
        self._snapshot_rewards = None
        self._init_encoding(self.search_space)
        
        # Initialize fireflies
        self.fireflies = self._initialize_fireflies()
    
    def _initialize_fireflies(self) -> List[Dict[str, Any]]:
        """Initialize fireflies with random positions."""
        fireflies = []
        for _ in range(self.population_size):
            position = np.random.rand(self.dimensions)
            firefly = {
                'position': position.copy(),
                'reward': -1.0,
            }
            fireflies.append(firefly)
        return fireflies
    
    def _calculate_distance(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """Calculate Euclidean distance between two fireflies."""
        return np.sqrt(np.sum((x1 - x2) ** 2))
    
    def _calculate_attractiveness(self, r: float) -> float:
        """Calculate attractiveness based on distance."""
        return self.beta0 * np.exp(-self.gamma * r ** 2)

    def _take_snapshot(self) -> None:
        """Cache all firefly positions and rewards for the current generation."""
        self._snapshot_positions = [
            firefly['position'].copy() for firefly in self.fireflies
        ]
        self._snapshot_rewards = [
            firefly['reward'] for firefly in self.fireflies
        ]
    
    def generate_topology(self) -> Tuple[Tuple[int, int], List[Dict[str, Any]], np.ndarray]:
        """
        Generate a candidate movement for the current firefly.

        One firefly is evaluated per call. All attraction terms are computed
        from the snapshot taken at the start of the generation, so updates
        during the generation do not affect later proposals.

        Returns:
            Tuple of ((i, j), topology, new_position)
        """
        if self._snapshot_positions is None:
            self._take_snapshot()

        i = self.firefly_i
        snapshot_i = self._snapshot_positions[i]
        new_position = snapshot_i.copy()

        # Move sequentially toward every peer that was brighter in the snapshot.
        for j, snapshot_j in enumerate(self._snapshot_positions):
            if self._snapshot_rewards[j] > self._snapshot_rewards[i]:
                r = self._calculate_distance(new_position, snapshot_j)
                beta = self._calculate_attractiveness(r)
                new_position = new_position + beta * (snapshot_j - new_position)

        new_position = new_position + self.alpha * (
            np.random.rand(self.dimensions) - 0.5
        )
        new_position = np.clip(new_position, 0, 1)
        
        topology = self._discretize_position(new_position)
        
        return (i, 0), topology, new_position
    
    def update(self, indices: Tuple[int, int], reward: float, state: Optional[np.ndarray] = None) -> None:
        """
        Update firefly position if new position is better.

        Args:
            indices: Tuple of (i, j) firefly indices
            reward: Reward achieved by the candidate solution
            state: The new position that was evaluated
        """
        if isinstance(indices, tuple):
            i = indices[0]
        else:
            i = int(indices)
        new_position = (
            state if state is not None
            else self.fireflies[i]['position'].copy()
        )
        
        # Greedy acceptance: update only if better
        if reward > self.fireflies[i]['reward']:
            self.fireflies[i]['position'] = new_position.copy()
            self.fireflies[i]['reward'] = reward
        
        # Update global best
        if reward > self._global_best_reward:
            self._global_best_reward = reward
            self._global_best_topology = self._discretize_position(new_position)
        
        # Advance to the next firefly; finish generation after N calls
        self.firefly_i += 1
        self.firefly_j = 0
        if self.firefly_i >= self.population_size:
            self.iteration += 1
            self.firefly_i = 0
            self.firefly_j = 0
            self._snapshot_positions = None
            self._snapshot_rewards = None
    
    def is_finished(self) -> bool:
        """Check if optimization is complete."""
        return self.iteration >= self.max_iterations
    
    def get_state(self) -> Dict[str, Any]:
        """Get the current state for checkpointing."""
        state = super().get_state()
        state.update({
            'iteration': self.iteration,
            'firefly_i': self.firefly_i,
            'firefly_j': self.firefly_j,
            'fireflies': [{
                'position': f['position'].tolist(),
                'reward': f['reward']
            } for f in self.fireflies],
            'snapshot_positions': (
                [p.tolist() for p in self._snapshot_positions]
                if self._snapshot_positions is not None else None
            ),
            'snapshot_rewards': (
                list(self._snapshot_rewards)
                if self._snapshot_rewards is not None else None
            ),
        })
        return state
    
    def set_state(self, state: Dict[str, Any]) -> None:
        """Restore the optimizer state from a checkpoint."""
        super().set_state(state)
        self.iteration = state.get('iteration', 0)
        self.firefly_i = state.get('firefly_i', 0)
        self.firefly_j = state.get('firefly_j', 0)
        
        fireflies_state = state.get('fireflies', [])
        self.fireflies = []
        for f_state in fireflies_state:
            self.fireflies.append({
                'position': np.array(f_state['position']),
                'reward': f_state['reward']
            })

        snapshot_positions = state.get('snapshot_positions')
        if snapshot_positions is not None:
            self._snapshot_positions = [np.array(p) for p in snapshot_positions]
        else:
            self._snapshot_positions = None

        snapshot_rewards = state.get('snapshot_rewards')
        if snapshot_rewards is not None:
            self._snapshot_rewards = list(snapshot_rewards)
        else:
            self._snapshot_rewards = None
