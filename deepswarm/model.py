import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np


def _make_activation(name):
    if name == 'relu':
        return nn.ReLU()
    if name == 'tanh':
        return nn.Tanh()
    if name == 'leaky_relu':
        return nn.LeakyReLU(0.01)
    raise ValueError(f"Unknown activation: {name!r}")


class DynamicNet(nn.Module):
    def __init__(self, topology, input_shape, output_shape):
        super(DynamicNet, self).__init__()
        self.layers = nn.ModuleList()
        self._build_model(topology, input_shape, output_shape)

    def _build_model(self, topology, input_shape, output_shape):
        in_channels = input_shape[0]
        h, w = input_shape[1], input_shape[2]
        is_flattened = False
        in_features = 0

        for layer_info in topology:
            layer_type = layer_info['type'].lower()
            if layer_type == 'conv2d':
                out_channels = layer_info['filters']
                self.layers.append(nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=layer_info['kernel_size'],
                    padding='same',
                ))
                self.layers.append(_make_activation(layer_info.get('activation', 'relu')))
                in_channels = out_channels
            elif layer_type == 'pool2d' or layer_type in ('max', 'avg'):
                pool_size = layer_info.get('pool_size', 2)
                pool_type = layer_info.get('pool_type', 'max') if layer_type == 'pool2d' else layer_type
                if pool_type == 'max':
                    self.layers.append(nn.MaxPool2d(kernel_size=pool_size, stride=pool_size))
                elif pool_type == 'avg':
                    self.layers.append(nn.AvgPool2d(kernel_size=pool_size, stride=pool_size))
                else:
                    raise ValueError(f"Unknown pool type: {pool_type!r}")
                h //= pool_size
                w //= pool_size
            elif layer_type == 'flatten':
                if not is_flattened:
                    self.layers.append(nn.Flatten())
                    is_flattened = True
                    in_features = in_channels * h * w
            elif layer_type == 'dense':
                if not is_flattened:
                    self.layers.append(nn.Flatten())
                    is_flattened = True
                    in_features = in_channels * h * w

                out_features = layer_info['units']
                self.layers.append(nn.Linear(in_features, out_features))
                in_features = out_features
                self.layers.append(_make_activation(layer_info.get('activation', 'relu')))
            elif layer_type == 'dropout':
                self.layers.append(nn.Dropout(layer_info['rate']))
            else:
                raise ValueError(f"Unknown layer type: {layer_info['type']!r}")

        if not is_flattened:
            self.layers.append(nn.Flatten())
            in_features = in_channels * h * w

        # Add final output layer
        self.layers.append(nn.Linear(in_features, output_shape))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class PyTorchBackend:
    def __init__(self, gpus=0):
        self.device = torch.device("cuda" if gpus > 0 and torch.cuda.is_available() else "cpu")
        print(f"Using {self.device} for training.")

    def create_model(self, topology, input_shape, output_shape):
        model = DynamicNet(topology, input_shape, output_shape).to(self.device)
        return model

    @staticmethod
    def _augment(inputs):
        if inputs.ndim != 4 or inputs.shape[1] != 3 or inputs.shape[2] != 32 or inputs.shape[3] != 32:
            return inputs
        padded = F.pad(inputs, (4, 4, 4, 4))
        n = padded.shape[0]
        top = torch.randint(0, 9, (n,), device=padded.device)
        left = torch.randint(0, 9, (n,), device=padded.device)
        # Vectorized crop: windows has shape (N, C, 9, 9, 32, 32); advanced
        # indexing selects one 32x32 window per sample without host syncs.
        windows = padded.unfold(2, 32, 1).unfold(3, 32, 1)
        batch_idx = torch.arange(n, device=padded.device)
        crops = windows[batch_idx, :, top, left]
        flip_mask = torch.rand(n, device=padded.device) < 0.5
        if flip_mask.any():
            crops[flip_mask] = torch.flip(crops[flip_mask], dims=[3])
        return crops

    def train_model(self, model, dataset, batch_size, epochs, verbose=1,
                    learning_rate=1e-3, augment=False, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        X_train = torch.from_numpy(dataset.training_examples).float()
        y_train = torch.from_numpy(dataset.training_labels).long()
        train_dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        model.train()
        for epoch in range(epochs):
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                if augment:
                    inputs = self._augment(inputs)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

    def evaluate_model(self, model, dataset, batch_size, split="testing"):
        examples = getattr(dataset, f"{split}_examples")
        labels = getattr(dataset, f"{split}_labels")
        X_eval = torch.from_numpy(examples).float()
        y_eval = torch.from_numpy(labels).long()
        eval_dataset = TensorDataset(X_eval, y_eval)
        eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for inputs, labels in eval_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return 100 * correct / total
