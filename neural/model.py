from torch import nn

from neural.mlp import X_tensor
from neural.mlp import y_tensor

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.model_layers = nn.Sequential(
            nn.Linear(X_tensor.shape[1], 32),
            nn.ReLU(),
            nn.Linear(32, 15),
            nn.ReLU(),
            nn.Linear(15, y_tensor.shape[1])
        )

    def forward(self, x):
        output = self.model_layers(x)
        return output