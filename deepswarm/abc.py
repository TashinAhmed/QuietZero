import random
import copy
import numpy as np

class ArtificialBeeColony:
    """
    Artificial Bee Colony (ABC) algorithm for Neural Architecture Search.
    """
    def __init__(self, settings):
        self.colony_size = settings['colony_size'] # Number of employed/onlooker bees
        self.limit = settings['limit'] # Limit for abandoning a food source
        self.max_iterations = settings['max_iterations']
        self.search_space = settings['search_space']

        # Internal state
        self.iteration = 0
        self.bee_index = 0
        self.topology_map, self.dimensions = self._create_topology_map()
        
        # Food sources (solutions)
        self.food_sources = self._initialize_sources()
        self.trials = np.zeros(self.colony_size) # Trial counter for abandonment
        
        # Best found solution
        self.global_best_reward = -1.0
        self.global_best_position = np.zeros(self.dimensions)
        self.global_best_topology = None
        self._phase = "employed" # Can be 'employed' or 'onlooker'

    def _create_topology_map(self):
        """Creates a map from a 1D vector to the discrete search space (same as PSO)."""
        topology_map = []
        dimensions = 0
        # This sequence should ideally be part of the settings for more flexibility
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

    def _initialize_sources(self):
        """Initializes the food sources (potential solutions)."""
        sources = []
        for _ in range(self.colony_size):
            position = np.random.rand(self.dimensions)
            source = {
                'position': position,
                'reward': -1.0,
            }
            sources.append(source)
        return sources

    def _discretize_position(self, position):
        """Converts a continuous position vector into a discrete NN topology."""
        topology_dict = {}
        topology = []
        
        for i, pos in enumerate(position):
            map_item = self.topology_map[i]
            layer_type = map_item['layer_type']
            param = map_item['param']
            values = map_item['values']
            
            choice_index = min(int(pos * len(values)), len(values) - 1)
            
            if layer_type not in topology_dict:
                topology_dict[layer_type] = {'type': layer_type}
            
            topology_dict[layer_type][param] = values[choice_index]
        
        layer_sequence = ['conv2d', 'pool2d', 'conv2d', 'pool2d', 'flatten', 'dense', 'dense']
        for l_type in layer_sequence:
            if l_type in topology_dict:
                 # This simple version re-uses params for repeated layers
                topology.append(topology_dict[l_type])
        
        return topology

    def generate_topology(self):
        """
        Generates the next topology to be evaluated.
        This cycles through the employed bees and then the onlooker bees.
        """
        # Determine which bee's turn it is
        bee_to_evaluate = self.bee_index % self.colony_size
        
        if self._phase == "employed":
            # Employed bees explore near their current source
            current_pos = self.food_sources[bee_to_evaluate]['position']
            partner_idx = random.choice([i for i in range(self.colony_size) if i != bee_to_evaluate])
            partner_pos = self.food_sources[partner_idx]['position']
            
            # Create a new candidate position
            new_pos = copy.deepcopy(current_pos)
            dim_to_change = random.randint(0, self.dimensions - 1)
            phi = random.uniform(-1, 1)
            new_pos[dim_to_change] = current_pos[dim_to_change] + phi * (current_pos[dim_to_change] - partner_pos[dim_to_change])
            new_pos = np.clip(new_pos, 0, 1)
            
            topology = self._discretize_position(new_pos)
            # We pass the new position along for the update phase
            return bee_to_evaluate, topology, new_pos

        elif self._phase == "onlooker":
            # Onlooker bees choose a source based on fitness (waggle dance)
            fitness = np.array([max(0, s['reward']) for s in self.food_sources])
            total_fitness = np.sum(fitness)
            if total_fitness == 0:
                # If all rewards are 0, choose randomly
                chosen_source_idx = random.randint(0, self.colony_size - 1)
            else:
                probabilities = fitness / total_fitness
                chosen_source_idx = np.random.choice(range(self.colony_size), p=probabilities)

            # Now, the onlooker acts like an employed bee on the chosen source
            current_pos = self.food_sources[chosen_source_idx]['position']
            partner_idx = random.choice([i for i in range(self.colony_size) if i != chosen_source_idx])
            partner_pos = self.food_sources[partner_idx]['position']
            
            new_pos = copy.deepcopy(current_pos)
            dim_to_change = random.randint(0, self.dimensions - 1)
            phi = random.uniform(-1, 1)
            new_pos[dim_to_change] = current_pos[dim_to_change] + phi * (current_pos[dim_to_change] - partner_pos[dim_to_change])
            new_pos = np.clip(new_pos, 0, 1)

            topology = self._discretize_position(new_pos)
            return chosen_source_idx, topology, new_pos

    def update(self, bee_index, reward, new_position):
        """
        Updates the food source based on the reward.
        This is the greedy selection step.
        """
        # If the new solution is better, update the food source
        if reward > self.food_sources[bee_index]['reward']:
            self.food_sources[bee_index]['position'] = new_position
            self.food_sources[bee_index]['reward'] = reward
            self.trials[bee_index] = 0 # Reset trial counter
        else:
            self.trials[bee_index] += 1 # Increment trial counter

        # Update global best
        if reward > self.global_best_reward:
            self.global_best_reward = reward
            self.global_best_position = new_position
            self.global_best_topology = self._discretize_position(new_position)

        # Move to the next bee
        self.bee_index += 1

        # Check if we need to switch phases or run the scout phase
        if self.bee_index % self.colony_size == 0:
            if self._phase == "employed":
                self._phase = "onlooker"
            elif self._phase == "onlooker":
                self._run_scout_phase()
                self._phase = "employed"
                self.iteration += 1

    def _run_scout_phase(self):
        """
        Check for abandoned food sources and replace them with new random ones.
        """
        for i in range(self.colony_size):
            if self.trials[i] >= self.limit:
                # Abandon this source and become a scout
                self.food_sources[i]['position'] = np.random.rand(self.dimensions)
                self.food_sources[i]['reward'] = -1.0 # Needs to be re-evaluated
                self.trials[i] = 0

    def is_finished(self):
        """Checks if the algorithm has completed its iterations."""
        return self.iteration >= self.max_iterations