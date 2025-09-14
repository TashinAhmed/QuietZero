from datetime import datetime
import numpy as np

class DeepSwarm:
    # Changed to accept a generic 'optimizer' object
    def __init__(self, backend, optimizer, settings):
        self.backend = backend
        self.optimizer = optimizer # Can be AntColony, ParticleSwarm, ABC, etc.
        self.settings = settings

    def find_architecture(self, dataset):
        print(f"Starting architecture search with {self.optimizer.__class__.__name__} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        input_shape = dataset.training_examples.shape[1:]
        output_shape = len(np.unique(dataset.training_labels))
        
        iteration_count = 0

        while not self.optimizer.is_finished():
            # Generate a new architecture (topology)
            # ABC returns an extra 'new_position' argument, so we handle it here
            optimizer_output = self.optimizer.generate_topology()
            if len(optimizer_output) == 3:
                # Handles ABC: (bee_index, topology, new_position)
                agent_id, topology, agent_state = optimizer_output
            else:
                # Handles PSO: (particle_index, topology)
                agent_id, topology = optimizer_output
                agent_state = None # PSO doesn't need this

            iteration_count += 1
            
            try:
                model = self.backend.create_model(topology, input_shape, output_shape)
                self.backend.train_model(
                    model,
                    dataset,
                    batch_size=self.settings['training']['batch_size'],
                    epochs=self.settings['training']['epochs']
                )
                reward = self.backend.evaluate_model(
                    model,
                    dataset,
                    batch_size=self.settings['training']['batch_size']
                )

                # Update the optimizer with the reward
                # Pass the agent's state back if it exists
                if agent_state is not None:
                    self.optimizer.update(agent_id, reward, agent_state)
                else:
                    self.optimizer.update(agent_id, reward)

                best_reward = self.optimizer.global_best_reward
                
                print(f"Evaluation {iteration_count} | "
                      f"Reward (Accuracy): {reward:.2f}% | "
                      f"Swarm Best Reward: {best_reward:.2f}%")

            except Exception as e:
                print(f"An error occurred for agent {agent_id}: {e}")
                if agent_state is not None:
                    self.optimizer.update(agent_id, 0, agent_state) # Penalize
                else:
                    self.optimizer.update(agent_id, 0)

        best_topology = self.optimizer.global_best_topology
        best_reward = self.optimizer.global_best_reward

        print(f"\nArchitecture search finished at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Best architecture found with reward: {best_reward:.2f}%")
        print("Best topology:", best_topology)
        
        return best_topology, best_reward