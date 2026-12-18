import torch
import torch.nn as nn

from src.activations import GELU


class FeedForward(nn.Module):
    def __init__(self, d_model, expansion_factor=4):
        super().__init__()

        self.d_model = d_model
        self.d_ff = d_model * expansion_factor

        self.fc1 = nn.Linear(d_model, self.d_ff)
        self.activation = GELU(approximate=True)
        self.fc2 = nn.Linear(self.d_ff, d_model)

    def forward(self, x):

        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)

        return x


if __name__ == "__main__":
    model = FeedForward(d_model=64, expansion_factor=4)

    x = torch.randn(2, 8, 64)

    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    print("Trainable parameters:", sum(p.numel() for p in model.parameters()))
