from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.benchmark import Timer

from src.activations import GELU

# Results directory
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Activation functions shared by both experiments
ACTIVATIONS = {
    "ReLU": F.relu,
    "Exact GELU": GELU(approximate=False),
    "Approximate GELU": GELU(approximate=True),
    "SiLU": F.silu,
}


def plot_activation_curves():

    x = torch.linspace(-6, 6, 2001)

    plt.figure(figsize=(10, 6))

    for name, activation in ACTIVATIONS.items():
        y = activation(x)

        plt.plot(x.detach().numpy(), y.detach().numpy(), label=name)

    plt.axhline(0, linewidth=0.8)
    plt.axvline(0, linewidth=0.8)

    plt.xlabel("Input")
    plt.ylabel("Activation Output")
    plt.title("Comparison of Activation Functions")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(RESULTS_DIR / "activation_curves.png", dpi=300)


def plot_gradient_curves():

    plt.figure(figsize=(10, 6))

    for name, activation in ACTIVATIONS.items():
        x = torch.linspace(-6, 6, 2001, requires_grad=True)

        y = activation(x)

        gradient = torch.autograd.grad(
            outputs=y, inputs=x, grad_outputs=torch.ones_like(y)
        )[0]

        plt.plot(x.detach().numpy(), gradient.detach().numpy(), label=name)

    plt.axhline(0, linewidth=0.8)
    plt.axhline(1, linewidth=0.8, linestyle="--")
    plt.axvline(0, linewidth=0.8)

    plt.xlabel("Input")
    plt.ylabel("Gradient")
    plt.title("Comparison of Activation Function Gradients")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(RESULTS_DIR / "gradient_curves.png", dpi=300)


def plot_approximation_error():

    x = torch.linspace(-6, 6, 10001, dtype=torch.float64)

    exact = GELU(approximate=False)(x)
    approx = GELU(approximate=True)(x)

    # Calculate errors
    error = (exact - approx).abs()

    max_error = error.max()
    mae = error.mean()
    rmse = ((exact - approx).square().mean()).sqrt()

    max_error_index = error.argmax()
    max_error_input = x[max_error_index]

    # Print experimental results
    print("\nGELU Approximation Analysis")
    print("-" * 40)

    print(f"Maximum Absolute Error: {max_error.item():.8f}")
    print(f"Mean Absolute Error:    {mae.item():.8f}")
    print(f"RMSE:                   {rmse.item():.8f}")
    print(f"Maximum Error at x:     {max_error_input.item():.6f}")

    # Plot approximation error
    plt.figure(figsize=(10, 6))

    plt.plot(x.numpy(), error.numpy(), label="Absolute Approximation Error")

    plt.scatter(max_error_input.item(), max_error.item(), label="Maximum Error")

    plt.xlabel("Input")
    plt.ylabel("Absolute Error")
    plt.title("Exact GELU vs Approximate GELU")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(RESULTS_DIR / "approximation_error.png", dpi=300)


def benchmark_activations():

    torch.manual_seed(42)

    x = torch.randn(8, 128, 768)

    activations = {
        "ReLU": F.relu,
        "SiLU": F.silu,
        "Custom Exact GELU": GELU(approximate=False),
        "Custom Approximate GELU": GELU(approximate=True),
        "PyTorch Exact GELU": lambda x: F.gelu(x, approximate="none"),
        "PyTorch Approximate GELU": lambda x: F.gelu(x, approximate="tanh"),
    }

    names = []
    forward_times = []
    backward_times = []

    print("\nActivation Performance Benchmark")
    print("-" * 70)

    for name, activation in activations.items():
        # Forward benchmark
        forward_timer = Timer(
            stmt="activation(x)",
            globals={
                "activation": activation,
                "x": x,
            },
            num_threads=1,
        )

        forward_result = forward_timer.blocked_autorange(min_run_time=1.0)

        # Forward + backward benchmark
        x_grad = x.clone().requires_grad_(True)

        def forward_backward():
            y = activation(x_grad)
            return torch.autograd.grad(y, x_grad, grad_outputs=torch.ones_like(y))[0]

        backward_timer = Timer(
            stmt="forward_backward()",
            globals={"forward_backward": forward_backward},
            num_threads=1,
        )

        backward_result = backward_timer.blocked_autorange(min_run_time=1.0)

        # Convert seconds to milliseconds
        forward_ms = forward_result.median * 1000
        backward_ms = backward_result.median * 1000

        names.append(name)
        forward_times.append(forward_ms)
        backward_times.append(backward_ms)

        print(f"\n{name}")
        print(f"Forward:           {forward_ms:.4f} ms")
        print(f"Forward+Backward:  {backward_ms:.4f} ms")

    # Plot forward performance
    plt.figure(figsize=(12, 6))

    plt.barh(names, forward_times)

    plt.xlabel("Median execution time (ms)")
    plt.title("Activation Forward-Pass Performance")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    plt.savefig(RESULTS_DIR / "forward_benchmark.png", dpi=300)

    # Plot forward + backward performance
    plt.figure(figsize=(12, 6))

    plt.barh(names, backward_times)

    plt.xlabel("Median execution time (ms)")
    plt.title("Activation Forward and Backward Performance")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    plt.savefig(RESULTS_DIR / "backward_benchmark.png", dpi=300)


def monte_carlo_gelu():

    torch.manual_seed(42)

    x = torch.linspace(-4, 4, 401, dtype=torch.float64)

    # Gaussian CDF
    probabilities = 0.5 * (1 + torch.erf(x / (2**0.5)))

    # Exact GELU reference
    exact = GELU(approximate=False)(x)

    sample_sizes = [10, 100, 1000, 10000]

    plt.figure(figsize=(12, 7))

    plt.plot(x.numpy(), exact.numpy(), label="Exact GELU", linewidth=3, linestyle="--")

    print("\nMonte Carlo GELU Experiment")
    print("-" * 50)

    for N in sample_sizes:
        # Generate independent Bernoulli samples
        masks = torch.bernoulli(probabilities.expand(N, -1))

        # Apply stochastic gating
        stochastic_outputs = masks * x

        # Estimate expected output
        estimated = stochastic_outputs.mean(dim=0)

        # Calculate approximation error
        rmse = ((estimated - exact).square().mean()).sqrt().item()

        print(f"Samples: {N:>6} | RMSE: {rmse:.8f}")

        plt.plot(x.numpy(), estimated.numpy(), label=f"Monte Carlo (N={N})", alpha=0.75)

    plt.xlabel("Input")
    plt.ylabel("Activation Output")
    plt.title("Monte Carlo Verification of GELU")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(RESULTS_DIR / "monte_carlo.png", dpi=300)


if __name__ == "__main__":
    print("Generating activation curves...")
    plot_activation_curves()

    print("Generating gradient curves...")
    plot_gradient_curves()

    print("Analysing approximation error...")
    plot_approximation_error()

    print("Benchmarking activation functions...")
    benchmark_activations()

    print("Running Monte Carlo simulation...")
    monte_carlo_gelu()

    print(f"\nResults saved to: {RESULTS_DIR}")

    plt.show()
    plt.close("all")
