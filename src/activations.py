import math

import torch
import torch.nn as nn


class GELU(nn.Module):
    def __init__(self, approximate=False):
        super().__init__()

        self.approximate = approximate

    def forward(self, x):

        if self.approximate:
            return (
                0.5
                * x
                * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))
            )

        return 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))


if __name__ == "__main__":
    exact = GELU(approximate=False)
    approx = GELU(approximate=True)

    x = torch.linspace(-3, 3, 7)

    print("Input:", x)
    print("Exact GELU:", exact(x))
    print("Approximate GELU:", approx(x))

    print("Maximum approximation error:", (exact(x) - approx(x)).abs().max().item())
