"""Baseline optimizers for architecture search: random search and regularized evolution."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import BaseOptimizer
from .encoding import EncodingMixin


class RandomSearch(EncodingMixin, BaseOptimizer):
    """Uniform random search over the shared architecture encoding."""

    def __init__(self, settings: Dict[str, Any]):
        super().__init__(settings)
        self.search_space = settings.get('search_space', {})
        self.max_iterations = settings.get('max_iterations', 10)
        self._init_encoding(self.search_space)
        self.iteration = 0
        self._pending_topologies: Dict[int, List[Dict[str, Any]]] = {}

    def generate_topology(self) -> Tuple[int, List[Dict[str, Any]], None]:
        """Sample a uniform position, decode it and return (eval_index, topology, None)."""
        eval_index = self.iteration
        position = np.random.rand(self._encoding.dimension_count)
        topology = self._discretize_position(position)
        self._pending_topologies[eval_index] = topology
        self.iteration += 1
        return eval_index, topology, None

    def update(self, agent_id: int, reward: float, state: Optional[Any] = None) -> None:
        """Track the global best candidate."""
        topology = self._pending_topologies.pop(agent_id, None)
        if state is not None:
            topology = state
        if self._global_best_topology is None or reward > self._global_best_reward:
            self._global_best_reward = float(reward)
            self._global_best_topology = topology

    def is_finished(self) -> bool:
        """Check whether the evaluation budget has been exhausted."""
        return self.iteration >= self.max_iterations

    def get_state(self) -> Dict[str, Any]:
        """Get the current state for checkpointing."""
        state = super().get_state()
        state.update({
            'iteration': self.iteration,
            'pending_topologies': {
                str(index): topology
                for index, topology in self._pending_topologies.items()
            },
        })
        return state

    def set_state(self, state: Dict[str, Any]) -> None:
        """Restore the optimizer state from a checkpoint."""
        super().set_state(state)
        self.iteration = state.get('iteration', 0)
        pending = state.get('pending_topologies', {})
        self._pending_topologies = {
            int(index): topology for index, topology in pending.items()
        }


class RegularizedEvolution(EncodingMixin, BaseOptimizer):
    """Regularized evolution (aging evolution) over choice-index genomes."""

    def __init__(self, settings: Dict[str, Any]):
        super().__init__(settings)
        self.search_space = settings.get('search_space', {})
        self.population_size = settings.get('population_size', 10)
        self.tournament_size = settings.get('tournament_size', 5)
        self.max_iterations = settings.get('max_iterations', 10)
        self._init_encoding(self.search_space)
        self.iteration = 0
        self._generated = 0
        self.population: List[Dict[str, Any]] = []
        self._pending_genomes: Dict[int, Tuple[int, ...]] = {}

    def _random_genome(self) -> Tuple[int, ...]:
        """Sample a random choice-index genome."""
        return tuple(
            int(np.random.randint(0, len(dimension.values)))
            for dimension in self._encoding.dimensions
        )

    def _select_parent(self) -> Tuple[int, ...]:
        """Run a tournament on the evaluated population and return the best genome."""
        if not self.population:
            raise RuntimeError("Cannot select a parent from an empty population")
        size = min(self.tournament_size, len(self.population))
        indices = np.random.choice(len(self.population), size=size, replace=False)
        best_index = max(
            (int(index) for index in indices),
            key=lambda index: self.population[index]['reward'],
        )
        return self.population[best_index]['genome']

    def _mutate(self, genome: Tuple[int, ...]) -> Tuple[int, ...]:
        """Copy a genome and mutate exactly one coordinate to a different value."""
        mutable = [
            index
            for index, dimension in enumerate(self._encoding.dimensions)
            if len(dimension.values) > 1
        ]
        if not mutable:
            raise ValueError("Cannot mutate a genome with no mutable dimensions")
        coordinate = mutable[int(np.random.randint(0, len(mutable)))]
        current = genome[coordinate]
        value_count = len(self._encoding.dimensions[coordinate].values)
        replacement = int(np.random.randint(0, value_count - 1))
        if replacement >= current:
            replacement += 1
        child = list(genome)
        child[coordinate] = replacement
        return tuple(child)

    def generate_topology(self) -> Tuple[int, List[Dict[str, Any]], Tuple[int, ...]]:
        """Generate an initial random genome or a mutated tournament winner."""
        child_id = self._generated
        if child_id < self.population_size:
            genome = self._random_genome()
        else:
            genome = self._mutate(self._select_parent())
        topology = self._encoding.decode_choices(genome)
        self._pending_genomes[child_id] = genome
        self._generated += 1
        return child_id, topology, genome

    def update(self, agent_id: int, reward: float, state: Optional[Any] = None) -> None:
        """Record the evaluated genome, retire the oldest entry and update the best."""
        genome = state if state is not None else self._pending_genomes.get(agent_id)
        self._pending_genomes.pop(agent_id, None)
        if genome is None:
            raise ValueError(f"No pending genome for agent id {agent_id!r}")
        genome = tuple(int(choice) for choice in genome)

        self.population.append({'genome': genome, 'reward': float(reward)})
        if len(self.population) > self.population_size:
            self.population.pop(0)

        if self._global_best_topology is None or reward > self._global_best_reward:
            self._global_best_reward = float(reward)
            self._global_best_topology = self._encoding.decode_choices(genome)
        self.iteration += 1

    def is_finished(self) -> bool:
        """Check whether the evaluation budget has been exhausted."""
        return self.iteration >= self.max_iterations

    def get_state(self) -> Dict[str, Any]:
        """Get the current state for checkpointing."""
        state = super().get_state()
        state.update({
            'iteration': self.iteration,
            'generated': self._generated,
            'population': [
                {'genome': list(entry['genome']), 'reward': entry['reward']}
                for entry in self.population
            ],
            'pending_genomes': {
                str(child_id): list(genome)
                for child_id, genome in self._pending_genomes.items()
            },
        })
        return state

    def set_state(self, state: Dict[str, Any]) -> None:
        """Restore the optimizer state from a checkpoint."""
        super().set_state(state)
        self.iteration = state.get('iteration', 0)
        self._generated = state.get('generated', self.iteration)
        self.population = [
            {
                'genome': tuple(int(choice) for choice in entry['genome']),
                'reward': float(entry['reward']),
            }
            for entry in state.get('population', [])
        ]
        pending = state.get('pending_genomes', {})
        self._pending_genomes = {
            int(child_id): tuple(int(choice) for choice in genome)
            for child_id, genome in pending.items()
        }
