import random
import copy
import numpy as np

class ParticleSwarm:
    """
    Particle Swarm Optimization algorithm for Neural Architecture Search.
    """
    def __init__(self, settings):
        # PSO-specific parameters
        self.swarm_size = settings['swarm_size']
        self.max_iterations = settings['max_iterations']
        self.inertia = settings['inertia']
        self.cognition = settings['cognition'] # Personal influence
        self.social = settings['social'] # Swarm influence
        self.search_space = settings['search_space']

        # Internal state
        self.iteration = 0
        self.particle_index = 0
        self.topology_map, self.dimensions = self._create_topology_map()
        
        # Swarm and bests
        self.swarm = self._initialize_swarm()
        self.global_best_reward = -1.0
        self.global_best_position = np.zeros(self.dimensions)
        self.global_best_topology = None

    def _create_topology_map(self):
        """Creates a map from a 1D vector to the discrete search space."""
        topology_map = []
        dimensions = 0
        layer_sequence = ['conv2d', 'pool2d', 'conv2d', 'pool2d', 'flatten', 'dense', 'dense']

        for layer_type in layer_sequence:
            if layer_type in self.search_space:
                params = self.search_space[layer_type]
                for param, values in params.items():
                    topology_map.append({
                        'layer_type': layer_type,
                        'param': param,
                        'values': values
                    })
                    dimensions += 1
        return topology_map, dimensions

    def _initialize_swarm(self):
        """Initializes the swarm of particles."""
        swarm = []
        for _ in range(self.swarm_size):
            position = np.random.rand(self.dimensions)
            particle = {
                'position': position,
                'velocity': np.random.rand(self.dimensions) * 0.1,
                'best_position': copy.deepcopy(position),
                'best_reward': -1.0,
            }
            swarm.append(particle)
        return swarm
    
    def _discretize_position(self, position):
        """Converts a continuous position vector into a discrete NN topology."""
        topology_dict = {}
        topology = []
        
        for i, pos in enumerate(position):
            map_item = self.topology_map[i]
            layer_type = map_item['layer_type']
            param = map_item['param']
            values = map_item['values']
            
            # Map continuous value [0, 1] to a discrete choice
            choice_index = int(pos * len(values))
            # Clamp index to be safe
            choice_index = min(choice_index, len(values) - 1)
            
            if layer_type not in topology_dict:
                topology_dict[layer_type] = {'type': layer_type}
            
            topology_dict[layer_type][param] = values[choice_index]
        
        # Ensure the layer sequence is correct
        layer_sequence = ['conv2d', 'pool2d', 'conv2d', 'pool2d', 'flatten', 'dense', 'dense']
        added_layers = {l_type: 0 for l_type in ['conv2d', 'dense', 'pool2d']}

        for l_type in layer_sequence:
            if l_type in topology_dict:
                # Handle layers that appear multiple times
                if l_type in added_layers and any(l_type in d.get('type', '') for d in topology):
                    # For simplicity, we use the same params for repeated layers.
                    # A more complex mapping could be used for unique params per layer.
                    pass
                topology.append(topology_dict[l_type])
        
        return topology

    def generate_topology(self):
        """Gets the next particle's topology to be evaluated."""
        if self.particle_index >= self.swarm_size:
            self.particle_index = 0
            self.iteration += 1

        particle = self.swarm[self.particle_index]
        topology = self._discretize_position(particle['position'])
        
        return self.particle_index, topology

    def update_swarm(self, particle_index, reward):
        """Updates a particle's velocity and position after evaluation."""
        particle = self.swarm[particle_index]
        
        # Update personal best
        if reward > particle['best_reward']:
            particle['best_reward'] = reward
            particle['best_position'] = copy.deepcopy(particle['position'])

        # Update global best
        if reward > self.global_best_reward:
            self.global_best_reward = reward
            self.global_best_position = copy.deepcopy(particle['position'])
            self.global_best_topology = self._discretize_position(self.global_best_position)

        # Update velocity
        r1, r2 = random.random(), random.random()
        inertia_term = self.inertia * particle['velocity']
        cognitive_term = self.cognition * r1 * (particle['best_position'] - particle['position'])
        social_term = self.social * r2 * (self.global_best_position - particle['position'])
        
        particle['velocity'] = inertia_term + cognitive_term + social_term

        # Update position and clamp to [0, 1] bounds
        particle['position'] += particle['velocity']
        particle['position'] = np.clip(particle['position'], 0, 1)

        self.particle_index += 1

    def is_finished(self):
        """Checks if the algorithm has completed its iterations."""
        return self.iteration >= self.max_iterations