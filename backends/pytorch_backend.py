import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from deepswarm.model import DynamicNet

class PyTorchBackend:
    """
    Backend for handling all PyTorch related operations:
    model creation, training, and evaluation.
    """
    def __init__(self, gpus=0):
        if gpus > 0 and torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("Using GPU for training.")
        else:
            self.device = torch.device("cpu")
            print("Using CPU for training.")

    def create_model(self, topology, input_shape, output_shape):
        """Builds and compiles a PyTorch model from a given topology."""
        model = DynamicNet(topology, input_shape).to(self.device)
        return model

    def train_model(self, model, dataset, batch_size, epochs, verbose=1):
        """Trains the PyTorch model."""
        X_train = torch.from_numpy(dataset.training_examples).float()
        y_train = torch.from_numpy(dataset.training_labels).long()
        train_dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters())

        model.train() 
        for epoch in range(epochs):
            running_loss = 0.0
            for i, (inputs, labels) in enumerate(train_loader):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            if verbose == 1:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}")

    def evaluate_model(self, model, dataset, batch_size):
        """Evaluates the PyTorch model and returns its accuracy."""
        X_test = torch.from_numpy(dataset.testing_examples).float()
        y_test = torch.from_numpy(dataset.testing_labels).long()
        test_dataset = TensorDataset(X_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        model.eval() 
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        return accuracy