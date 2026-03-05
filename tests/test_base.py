"""Tests for the BaseOptimizer abstract class."""

import pytest
from deepswarm.base import BaseOptimizer


class ConcreteOptimizer(BaseOptimizer):
    """Concrete implementation for testing."""
    
    def __init__(self, settings):
        super().__init__(settings)
        self.iteration = 0
        self.max_iterations = settings.get('max_iterations', 10)
    
    def generate_topology(self):
        self.iteration += 1
        return (self.iteration, {'layers': 2}, None)
    
    def update(self, agent_id, reward, state=None):
        if reward > self._global_best_reward:
            self._global_best_reward = reward
            self._global_best_topology = [{'layer': agent_id}]
    
    def is_finished(self):
        return self.iteration >= self.max_iterations


class TestBaseOptimizer:
    """Test suite for BaseOptimizer."""
    
    def test_initialization(self):
        """Test optimizer initializes correctly."""
        settings = {'max_iterations': 5}
        optimizer = ConcreteOptimizer(settings)
        
        assert optimizer.settings == settings
        assert optimizer.global_best_reward == -1.0
        assert optimizer.global_best_topology is None
    
    def test_global_best_reward_property(self):
        """Test global_best_reward property."""
        optimizer = ConcreteOptimizer({})
        
        assert optimizer.global_best_reward == -1.0
        
        optimizer.update(1, 0.85)
        assert optimizer.global_best_reward == 0.85
        
        optimizer.update(2, 0.90)
        assert optimizer.global_best_reward == 0.90
        
        # Lower reward should not update
        optimizer.update(3, 0.80)
        assert optimizer.global_best_reward == 0.90
    
    def test_global_best_topology_property(self):
        """Test global_best_topology property."""
        optimizer = ConcreteOptimizer({})
        
        assert optimizer.global_best_topology is None
        
        optimizer.update(1, 0.85)
        assert optimizer.global_best_topology == [{'layer': 1}]
        
        optimizer.update(2, 0.90)
        assert optimizer.global_best_topology == [{'layer': 2}]
    
    def test_get_state(self):
        """Test get_state for checkpointing."""
        settings = {'max_iterations': 5}
        optimizer = ConcreteOptimizer(settings)
        optimizer.update(1, 0.85)
        
        state = optimizer.get_state()
        
        assert 'settings' in state
        assert 'global_best_reward' in state
        assert 'global_best_topology' in state
        assert state['global_best_reward'] == 0.85
        assert state['global_best_topology'] == [{'layer': 1}]
    
    def test_set_state(self):
        """Test set_state for restoring from checkpoint."""
        optimizer1 = ConcreteOptimizer({'max_iterations': 5})
        optimizer1.update(1, 0.85)
        state = optimizer1.get_state()
        
        optimizer2 = ConcreteOptimizer({})
        optimizer2.set_state(state)
        
        assert optimizer2.global_best_reward == 0.85
        assert optimizer2.global_best_topology == [{'layer': 1}]
    
    def test_is_finished(self):
        """Test is_finished method."""
        optimizer = ConcreteOptimizer({'max_iterations': 3})
        
        assert not optimizer.is_finished()
        
        optimizer.generate_topology()
        assert not optimizer.is_finished()
        
        optimizer.generate_topology()
        optimizer.generate_topology()
        assert optimizer.is_finished()
    
    def test_generate_topology_returns_tuple(self):
        """Test generate_topology returns correct tuple format."""
        optimizer = ConcreteOptimizer({})
        
        result = optimizer.generate_topology()
        
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert isinstance(result[0], int)  # agent_id
        assert isinstance(result[1], dict)  # topology
    
    def test_cannot_instantiate_abstract_class(self):
        """Test that BaseOptimizer cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseOptimizer({})
    
    def test_abstract_methods_must_be_implemented(self):
        """Test that all abstract methods must be implemented."""
        class IncompleteOptimizer(BaseOptimizer):
            pass
        
        with pytest.raises(TypeError):
            IncompleteOptimizer({})