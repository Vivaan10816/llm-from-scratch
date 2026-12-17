# Experiment 001 — Comparative Analysis of Activation Functions

## Objective

Investigate the mathematical behaviour, gradient characteristics, approximation accuracy, computational efficiency and probabilistic interpretation of activation functions used in neural networks and modern language models.

## Experimental Configuration

- Framework: PyTorch
- Device: CPU
- Benchmark precision: FP32
- Approximation error precision: FP64
- Benchmark tensor shape: (8, 128, 768)
- Benchmark threads: 1
- Random seed: 42 for benchmarking inputs and Monte Carlo simulation

## Key Results

### Activation and Gradient Analysis

GELU and SiLU exhibit smooth, non-monotonic behaviour and preserve some negative activations. Both permit negative derivatives and derivatives exceeding one.

### GELU Approximation Accuracy

- Maximum absolute error: 0.00047324
- Mean absolute error: 0.00013353
- RMSE: 0.00020136
- Maximum error location: approximately ±2.6988

### Performance Benchmark

| Implementation | Forward (ms) | Forward + Backward (ms) |
|---|---:|---:|
| ReLU | 0.1041 | 2.4202 |
| SiLU | 0.4179 | 3.3822 |
| Custom Exact GELU | 4.2084 | 11.2242 |
| Custom Approximate GELU | 5.0261 | 11.6191 |
| PyTorch Exact GELU | 0.4476 | 3.6383 |
| PyTorch Approximate GELU | 1.6712 | 5.1834 |

Exact GELU was faster than approximate GELU under the evaluated configuration. PyTorch's optimised implementations substantially outperformed the custom implementations.

### Monte Carlo Simulation

| Samples | RMSE |
|---:|---:|
| 10 | 0.07219245 |
| 100 | 0.02371880 |
| 1,000 | 0.00809626 |
| 10,000 | 0.00240930 |

The observed convergence is consistent with the theoretical Monte Carlo error scaling of O(N⁻¹/²).

## Limitations

Performance results are hardware- and implementation-dependent. The experiments do not establish the superiority of any activation function in downstream language modelling tasks.

## Conclusion

The experiments illustrate the mathematical properties of GELU, quantify its approximation accuracy and demonstrate the importance of optimised computational kernels in practical deep learning systems.
