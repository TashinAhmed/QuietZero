import random
import copy

class AntColony:
    def __init__(self, settings):
        self.alpha = settings['alpha']
        self.beta = settings['beta']
        self.rho = settings['rho']
        self.q = settings['q']
        self.max_iterations = settings['max_iterations']
        self.search_space = settings['search_space']
        self.iteration = 0
        self.pheromones = self.initialize_pheromones()
        self.best_topology = None
        self.best_reward = -1.0

    def initialize_pheromones(self):
        pheromones = {}
        for node_type, params in self.search_space.items():
            pheromones[node_type] = {}
            for param, values in params.items():
                if isinstance(values, list):
                    pheromones[node_type][param] = {value: 1.0 for value in values}
        return pheromones

    def generate_ant(self):
        self.iteration += 1
        return self.generate_topology()

    def generate_topology(self):
        topology = []
        layer_sequence = ['conv2d', 'pool2d', 'conv2d', 'pool2d', 'flatten', 'dense', 'dense']
        for layer_type in layer_sequence:
            node = {'type': layer_type}
            if layer_type in self.search_space:
                params = self.search_space[layer_type]
                for param, values in params.items():
                    if isinstance(values, list):
                        choices = self.pheromones[layer_type][param]
                        chosen_value = self.probabilistic_choice(choices)
                        node[param] = chosen_value
            topology.append(node)
        return topology

    def probabilistic_choice(self, choices):
        total_pheromone = sum(choices.values())
        probabilities = [p / total_pheromone for p in choices.values()]
        chosen = random.choices(list(choices.keys()), weights=probabilities, k=1)[0]
        return chosen

    def update_pheromone(self, topology, reward):
        for node_type, params in self.pheromones.items():
            for param, values in params.items():
                for value, pheromone in values.items():
                    self.pheromones[node_type][param][value] *= (1 - self.rho)
        if reward > 0:
            for node in topology:
                node_type = node['type']
                if node_type in self.search_space:
                    for param, chosen_value in node.items():
                        if param != 'type' and param in self.pheromones[node_type]:
                            self.pheromones[node_type][param][chosen_value] += (self.q * reward)
        if reward > self.best_reward:
            self.best_reward = reward
            self.best_topology = copy.deepcopy(topology)

    def is_finished(self):
        return self.iteration >= self.max_iterations