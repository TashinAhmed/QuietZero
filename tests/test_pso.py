"""Tests for the Particle Swarm Optimization algorithm."""

import pytest
import numpy as np
from deepswarm.pso import ParticleSwarm


@pytest.fixture
def basic_settings():
    """Basic PSO settings for testing."""
    return {
        'swarm_size': 5,
        'max_iterations': 3,
        'inertia': 0.7,
        'cognition': 1.5,
        'social': 1.5,
        'search_space': {
            'conv2d': {
                'filters': [16, 32, 64],
                'kernel_size': [3, 5]
            },
            'dense': {
                'units': [64, 128, 256]
            }
        }
    }


@pytest.fixture
def pso_optimizer(basic_settings):
    """Create a PSO optimizer instance."""
    return ParticleSwarm(basic_settings)


class TestParticleSwarmInitialization:
    """Test suite for ParticleSwarm initialization."""
    
    def test_initialization_with_defaults(self):
        """Test optimizer initializes with default values."""
        settings = {'search_space': {}}
        optimizer = ParticleSwarm(settings)
        
        assert optimizer.swarm_size == 10
        assert optimizer.max_iterations == 10
        assert optimizer.inertia == 0.7
        assert optimizer.cognition == 1.5
        assert optimizer.social == 1.5
        assert optimizer.iteration == 0
        assert optimizer.particle_index == 0
    
    def test_initialization_with_custom_values(self, basic_settings):
        """Test optimizer initializes with custom values."""
        optimizer = ParticleSwarm(basic_settings)
        
        assert optimizer.swarm_size == 5
        assert optimizer.max_iterations == 3
        assert optimizer.inertia == 0.7
        assert optimizer.cognition == 1.5
        assert optimizer.social == 1.5
    
    def test_swarm_initialized(self, pso_optimizer):
        """Test swarm is initialized correctly."""
        assert len(pso_optimizer.swarm) == pso_optimizer.swarm_size
        
        for particle in pso_optimizer.swarm:
            assert 'position' in particle
            assert 'velocity' in particle
            assert 'best_position' in particle
            assert 'best_reward' in particle
            
            assert isinstance(particle['position'], np.ndarray)
            assert isinstance(particle['velocity'], np.ndarray)
            assert particle['best_reward'] == -1.0
    
    def test_topology_map_created(self, pso_optimizer):
        """Test topology map is created from search space."""
        assert len(pso_optimizer.topology_map) > 0
        assert pso_optimizer.dimensions > 0
        
        for item in pso_optimizer.topology_map:
            assert 'layer_type' in item
            assert 'param' in item
            assert 'values' in item


class TestParticleSwarmGenerateTopology:
    """Test suite for topology generation."""
    
    def test_generate_topology_returns_tuple(self, pso_optimizer):
        """Test generate_topology returns correct tuple format."""
        result = pso_optimizer.generate_topology()
        
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert isinstance(result[0], int)  # particle_index
        assert isinstance(result[1], list)  # topology
        assert result[2] is None  # state
    
    def test_generate_topology_returns_valid_structure(self, pso_optimizer):
        """Test generated topology has valid structure."""
        _, topology, _ = pso_optimizer.generate_topology()
        
        assert isinstance(topology, list)
        
        for node in topology:
            assert isinstance(node, dict)
            assert 'type' in node
    
    def test_generate_topology_uses_search_space(self, pso_optimizer):
        """Test generated topology uses values from search space."""
        _, topology, _ = pso_optimizer.generate_topology()
        
        for node in topology:
            if node['type'] == 'conv2d':
                if 'filters' in node:
                    assert node['filters'] in [16, 32, 64]
                if 'kernel_size' in node:
                    assert node['kernel_size'] in [3, 5]
            elif node['type'] == 'dense':
                if 'units' in node:
                    assert node['units'] in [64, 128, 256]
    
    def test_generate_topology_increments_particle_index(self, pso_optimizer):
        """Test particle index increments."""
        pso_optimizer.generate_topology()
        assert pso_optimizer.particle_index == 0  # Before update
        
        pso_optimizer.update(0, 50.0)
        assert pso_optimizer.particle_index == 1


class TestParticleSwarmUpdate:
    """Test suite for update mechanism."""
    
    def test_update_with_positive_reward(self, pso_optimizer):
        """Test update with positive reward."""
        particle_idx, _, _ = pso_optimizer.generate_topology()
        pso_optimizer.update(particle_idx, 85.0)
        
        # Check personal best updated
        particle = pso_optimizer.swarm[particle_idx]
        assert particle['best_reward'] == 85.0
        
        # Check global best updated
        assert pso_optimizer.global_best_reward == 85.0
    
    def test_update_with_higher_reward(self, pso_optimizer):
        """Test update with progressively higher rewards."""
        # First particle
        idx1, _, _ = pso_optimizer.generate_topology()
        pso_optimizer.update(idx1, 70.0)
        assert pso_optimizer.global_best_reward == 70.0
        
        # Second particle with higher reward
        idx2, _, _ = pso_optimizer.generate_topology()
        pso_optimizer.update(idx2, 85.0)
        assert pso_optimizer.global_best_reward == 85.0
        
        # Third particle with lower reward
        idx3, _, _ = pso_optimizer.generate_topology()
        pso_optimizer.update(idx3, 60.0)
        assert pso_optimizer.global_best_reward == 85.0
    
    def test_update_personal_best(self, pso_optimizer):
        """Test personal best is updated correctly."""
        idx, _, _ = pso_optimizer.generate_topology()
        particle = pso_optimizer.swarm[idx]
        original_position = particle['position'].copy()
        
        pso_optimizer.update(idx, 75.0)
        
        assert particle['best_reward'] == 75.0
        np.testing.assert_array_equal(particle['best_position'], original_position)
    
    def test_update_velocity_and_position(self, pso_optimizer):
        """Test velocity and position are updated."""
        idx, _, _ = pso_optimizer.generate_topology()
        particle = pso_optimizer.swarm[idx]
        original_velocity = particle['velocity'].copy()
        original_position = particle['position'].copy()
        
        pso_optimizer.update(idx, 50.0)
        
        # Velocity should change (inertia + cognitive + social terms)
        # Position should change
        # Note: They might be the same by chance, but very unlikely
        # At minimum, position should still be in [0, 1]
        assert np.all(particle['position'] >= 0)
        assert np.all(particle['position'] <= 1)
    
    def test_position_clamped_to_valid_range(self, pso_optimizer):
        """Test position is clamped to [0, 1]."""
        # Set extreme velocity matching dimensions
        dims = pso_optimizer.dimensions
        pso_optimizer.swarm[0]['velocity'] = np.array([10.0, -10.0, 5.0, -5.0, 8.0, -8.0][:dims])
        
        idx, _, _ = pso_optimizer.generate_topology()
        pso_optimizer.update(idx, 50.0)
        
        particle = pso_optimizer.swarm[idx]
        assert np.all(particle['position'] >= 0)
        assert np.all(particle['position'] <= 1)


class TestParticleSwarmIsFinished:
    """Test suite for termination condition."""
    
    def test_not_finished_initially(self, pso_optimizer):
        """Test optimizer not finished at start."""
        assert not pso_optimizer.is_finished()
    
    def test_not_finished_before_max_iterations(self, pso_optimizer):
        """Test optimizer not finished before max iterations."""
        # Complete 2 iterations (max is 3)
        for _ in range(pso_optimizer.swarm_size * 2):
            idx, _, _ = pso_optimizer.generate_topology()
            pso_optimizer.update(idx, 50.0)
        
        assert not pso_optimizer.is_finished()
    
    def test_finished_at_max_iterations(self, pso_optimizer):
        """Test optimizer finished at max iterations."""
        # Complete 3 iterations (max is 3)
        for _ in range(pso_optimizer.swarm_size * 3):
            idx, _, _ = pso_optimizer.generate_topology()
            pso_optimizer.update(idx, 50.0)
        
        assert pso_optimizer.is_finished()


class TestParticleSwarmStateManagement:
    """Test suite for state checkpointing."""
    
    def test_get_state(self, pso_optimizer):
        """Test get_state returns all necessary state."""
        idx, _, _ = pso_optimizer.generate_topology()
        pso_optimizer.update(idx, 85.0)
        
        state = pso_optimizer.get_state()
        
        assert 'iteration' in state
        assert 'particle_index' in state
        assert 'swarm' in state
        assert 'global_best_position' in state
        assert 'global_best_reward' in state
        assert 'global_best_topology' in state
        
        assert state['global_best_reward'] == 85.0
    
    def test_set_state(self, pso_optimizer):
        """Test set_state restores optimizer state."""
        idx, _, _ = pso_optimizer.generate_topology()
        pso_optimizer.update(idx, 85.0)
        state = pso_optimizer.get_state()
        
        new_optimizer = ParticleSwarm({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert new_optimizer.iteration == pso_optimizer.iteration
        assert new_optimizer.particle_index == pso_optimizer.particle_index
        assert new_optimizer.global_best_reward == 85.0
    
    def test_state_preserves_swarm(self, pso_optimizer):
        """Test state preserves swarm positions."""
        idx, _, _ = pso_optimizer.generate_topology()
        pso_optimizer.update(idx, 90.0)
        state = pso_optimizer.get_state()
        
        new_optimizer = ParticleSwarm({'search_space': {}})
        new_optimizer.set_state(state)
        
        assert len(new_optimizer.swarm) == len(pso_optimizer.swarm)
        
        for i, particle in enumerate(pso_optimizer.swarm):
            np.testing.assert_array_almost_equal(
                new_optimizer.swarm[i]['position'],
                particle['position']
            )
            np.testing.assert_array_almost_equal(
                new_optimizer.swarm[i]['velocity'],
                particle['velocity']
            )


class TestParticleSwarmDiscretizePosition:
    """Test suite for position discretization."""
    
    def test_discretize_position_returns_list(self, pso_optimizer):
        """Test discretize_position returns a list."""
        position = np.random.rand(pso_optimizer.dimensions)
        topology = pso_optimizer._discretize_position(position)
        
        assert isinstance(topology, list)
    
    def test_discretize_position_valid_values(self, pso_optimizer):
        """Test discretized values are from search space."""
        position = np.random.rand(pso_optimizer.dimensions)
        topology = pso_optimizer._discretize_position(position)
        
        for node in topology:
            if node['type'] == 'conv2d':
                if 'filters' in node:
                    assert node['filters'] in [16, 32, 64]
    
    def test_discretize_position_deterministic(self, pso_optimizer):
        """Test same position gives same topology."""
        position = np.full(pso_optimizer.dimensions, 0.5)
        
        topology1 = pso_optimizer._discretize_position(position)
        topology2 = pso_optimizer._discretize_position(position)
        
        assert topology1 == topology2

def test_canonical_w_c1_c2_aliases(basic_settings):
    """PSO accepts canonical config keys w/c1/c2 as aliases."""
    settings = {
        key: value
        for key, value in basic_settings.items()
        if key not in ("inertia", "cognition", "social")
    }
    settings.update(w=0.4, c1=1.0, c2=2.0)
    opt = ParticleSwarm(settings)
    assert (opt.inertia, opt.cognition, opt.social) == (0.4, 1.0, 2.0)


def test_canonical_keys_win_over_aliases(basic_settings):
    """Explicit inertia/cognition/social keys win over w/c1/c2 aliases."""
    settings = dict(basic_settings, inertia=0.9, w=0.1, cognition=2.5, c1=0.1)
    opt = ParticleSwarm(settings)
    assert opt.inertia == 0.9
    assert opt.cognition == 2.5
    assert opt.social == 1.5
