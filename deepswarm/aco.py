"""
Ant Colony Optimization (ACO) for Neural Architecture Search.
"""

import random
import copy
import numpy as np
from typing import Tuple, List, Dict, Any, Optional

from .base import BaseOptimizer
from .encoding import EncodingSchema


class AntColony(BaseOptimizer):
    """
    Ant Colony Optimization algorithm for Neural Architecture Search.
    
    ACO simulates the foraging behavior of ants to find optimal paths (architectures).
    Pheromone trails guide the search toward promising regions of the search space.
    
    Attributes:
        alpha: Relative importance of pheromone trail
        beta: Relative importance of heuristic information (not used in basic version)
        rho: Pheromone evaporation rate
        q: Constant for pheromone deposit
        max_iterations: Number of generations
        ant_count: Number of ants per generation
        search_space: Dictionary defining the architecture search space
    """
    
    def __init__(self, settings: Dict[str, Any]):
        """
        Initialize the Ant Colony Optimizer.
        
        Args:
            settings: Dictionary containing:
                - alpha: Pheromone importance (default: 1.0)
                - beta: Heuristic importance (default: 1.0)
                - rho: Evaporation rate (default: 0.1)
                - q: Pheromone deposit constant (default: 1.0)
                - max_iterations: Number of generations (default: 10)
                - ant_count: Number of ants per generation (default: max_iterations)
                - search_space: Architecture search space definition
        """
        super().__init__(settings)
        self.alpha = settings.get('alpha', 1.0)
        self.beta = settings.get('beta', 1.0)
        self.rho = settings.get('rho', 0.1)
        self.q = settings.get('q', 1.0)
        self.max_iterations = settings.get('max_iterations', 10)
        self.search_space = settings.get('search_space', {})
        
        # Internal state
        self.iteration = 0
        self.ant_count = settings.get('ant_count', self.max_iterations)
        self._ant_index = 0
        self._encoding = EncodingSchema(self.search_space)
        self.pheromones = self._initialize_pheromones()
        self._pending: Dict[int, Tuple[Tuple[int, ...], List[Dict[str, Any]]]] = {}
        self._pending_rewards: Dict[int, float] = {}
        
        # Current topology being evaluated (for compatibility)
        self._current_choices = None
        self._current_topology = None
        self._local_best_reward = -1.0
    
    def _initialize_pheromones(self) -> List[np.ndarray]:
        """
        Initialize one pheromone array per per-occurrence encoding dimension.

        Returns:
            List of 1-D arrays of ones indexed by choice index
        """
        return [
            np.ones(len(dimension.values), dtype=float)
            for dimension in self._encoding.dimensions
        ]
    
    def generate_topology(self) -> Tuple[int, List[Dict[str, Any]], None]:
        """
        Generate a neural network topology for the next ant in the generation.

        Returns:
            Tuple of (ant_id, topology, None) - no additional state needed for ACO
        """
        agent_id = self._ant_index
        self._ant_index += 1
        choices = self._build_choices()
        topology = self._encoding.decode_choices(choices)
        self._pending[agent_id] = (choices, topology)
        # Store current choices/topology for compatibility.
        self._current_choices = choices
        self._current_topology = topology
        return agent_id, topology, None

    def _build_choices(self) -> Tuple[int, ...]:
        """Sample one pheromone-guided choice index per schema dimension."""
        return tuple(
            self._choose_choice_index(dimension_index)
            for dimension_index in range(self._encoding.dimension_count)
        )

    def _choose_choice_index(self, dimension_index: int) -> int:
        """Sample a choice index for one dimension using current pheromone levels."""
        weights = self.pheromones[dimension_index]
        if float(np.sum(weights)) <= 0:
            return random.randrange(len(weights))
        return random.choices(
            range(len(weights)), weights=weights.tolist(), k=1
        )[0]

    def _build_topology(self, choices: Optional[Tuple[int, ...]] = None) -> List[Dict[str, Any]]:
        """
        Build a topology from choice indices or a freshly sampled choice tuple.
        
        Returns:
            List of layer dictionaries defining the neural network architecture
        """
        if choices is None:
            choices = self._build_choices()
        return self._encoding.decode_choices(choices)
    
    def _probabilistic_choice(self, choices: Dict[Any, float]) -> Any:
        """
        Make a probabilistic choice based on pheromone levels.
        
        Args:
            choices: Dictionary mapping values to pheromone levels
            
        Returns:
            The chosen value based on probability distribution
        """
        total_pheromone = sum(choices.values())
        if total_pheromone == 0:
            return random.choice(list(choices.keys()))
        
        probabilities = [p / total_pheromone for p in choices.values()]
        chosen = random.choices(list(choices.keys()), weights=probabilities, k=1)[0]
        return chosen
    
    def update(self, agent_id: int, reward: float, state: Optional[Any] = None) -> None:
        """
        Record an ant's reward and batch pheromone updates per generation.

        Pheromone evaporation and deposition happen once, when the last ant
        of the generation has been updated. The global best reward/topology
        are updated immediately on every improving reward so truncated
        generations still contribute to ``best_*``.

        Args:
            agent_id: Identifier for the ant
            reward: The accuracy/fitness achieved by the topology
            state: Not used in ACO
        """
        if agent_id not in self._pending:
            return

        self._pending_rewards[agent_id] = reward

        # Update local best
        if reward > self._local_best_reward:
            self._local_best_reward = reward

        # Track the global best immediately so truncated (partial) generations
        # and zero rewards still update best_reward/best_topology. Pheromone
        # evaporation/deposition stays batched per generation below.
        _, topology = self._pending[agent_id]
        if reward > self._global_best_reward:
            self._global_best_reward = reward
            self._global_best_topology = copy.deepcopy(topology)

        if len(self._pending_rewards) >= self.ant_count:
            self._evaporate_pheromones()

            for pending_id, (choices, topology) in self._pending.items():
                pending_reward = self._pending_rewards.get(pending_id)
                if pending_reward is None or pending_reward <= 0:
                    continue
                self._deposit_pheromone(choices, pending_reward)

            self._pending.clear()
            self._pending_rewards.clear()
            self._ant_index = 0
            self.iteration += 1
    
    def _evaporate_pheromones(self) -> None:
        """Apply pheromone evaporation to all trails."""
        for pheromones in self.pheromones:
            pheromones *= (1 - self.rho)
    
    def _deposit_pheromone(self, choices: Tuple[int, ...], reward: float) -> None:
        """
        Deposit pheromone on the paths taken by a successful ant.
        
        Args:
            choices: Chosen choice index per encoding dimension
            reward: The reward achieved
        """
        deposit = self.q * (reward / 100.0)  # Normalize reward
        for dimension_index, choice in enumerate(choices):
            self.pheromones[dimension_index][choice] += deposit
    
    def is_finished(self) -> bool:
        """
        Check if the optimization is complete.
        
        Returns:
            True if maximum iterations reached
        """
        return self.iteration >= self.max_iterations
    
    def get_state(self) -> Dict[str, Any]:
        """
        Get the current state for checkpointing.
        
        Returns:
            Dictionary containing all state needed to resume
        """
        state = super().get_state()
        state.update({
            'iteration': self.iteration,
            'ant_index': self._ant_index,
            'pending': {
                int(agent_id): (tuple(choices), copy.deepcopy(topology))
                for agent_id, (choices, topology) in self._pending.items()
            },
            'pending_rewards': copy.deepcopy(self._pending_rewards),
            'pheromones': [p.tolist() for p in self.pheromones],
            'local_best_reward': self._local_best_reward,
            'current_topology': copy.deepcopy(self._current_topology)
        })
        return state
    
    def set_state(self, state: Dict[str, Any]) -> None:
        """
        Restore the optimizer state from a checkpoint.
        
        Args:
            state: Dictionary containing previously saved state
        """
        super().set_state(state)
        self.iteration = state.get('iteration', 0)
        self._ant_index = state.get('ant_index', 0)

        self._pending = {}
        for agent_id, entry in state.get('pending', {}).items():
            choices, topology = entry
            self._pending[int(agent_id)] = (
                tuple(choices), copy.deepcopy(topology)
            )
        self._pending_rewards = {
            int(agent_id): reward
            for agent_id, reward in state.get('pending_rewards', {}).items()
        }

        pheromones_state = state.get('pheromones')
        if pheromones_state is None:
            self.pheromones = self._initialize_pheromones()
        else:
            self.pheromones = [
                np.array(pheromones, dtype=float)
                for pheromones in pheromones_state
            ]
        self._local_best_reward = state.get('local_best_reward', -1.0)
        self._current_topology = state.get('current_topology', None)
