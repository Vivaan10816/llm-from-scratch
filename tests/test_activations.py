import torch
import torch.nn.functional as F

from src.activations import GELU


def test_gelu_output_shape():
    model = GELU()
    x = torch.randn(2, 8, 64)

    assert model(x).shape == x.shape


def test_gelu_exact_correctness():
    model = GELU(approximate=False)
    x = torch.linspace(-10, 10, 1000)

    actual = model(x)
    expected = F.gelu(x, approximate="none")

    torch.testing.assert_close(actual, expected)


def test_gelu_approximate_correctness():
    model = GELU(approximate=True)
    x = torch.linspace(-10, 10, 1000)

    actual = model(x)
    expected = F.gelu(x, approximate="tanh")

    torch.testing.assert_close(actual, expected)


def test_gelu_approximation_error():
    exact = GELU(approximate=False)
    approx = GELU(approximate=True)

    x = torch.linspace(-10, 10, 10000)

    error = (exact(x) - approx(x)).abs().max()

    assert error.item() < 5e-4


def test_gelu_zero_input():
    x = torch.zeros(10)

    for approximate in [False, True]:
        model = GELU(approximate=approximate)

        torch.testing.assert_close(model(x), torch.zeros_like(x))


def test_gelu_gradient_correctness():
    for approximate in [False, True]:
        model = GELU(approximate=approximate)

        x1 = torch.linspace(-5, 5, 1000).requires_grad_()
        x2 = x1.detach().clone().requires_grad_()

        actual = model(x1)

        expected = F.gelu(x2, approximate="tanh" if approximate else "none")

        actual.sum().backward()
        expected.sum().backward()

        torch.testing.assert_close(x1.grad, x2.grad, atol=1e-6, rtol=1e-5)


def test_gelu_parameter_count():
    model = GELU()

    assert sum(p.numel() for p in model.parameters()) == 0


def test_gelu_numerical_stability():
    x = torch.tensor([-100.0, -50.0, 0.0, 50.0, 100.0])

    for approximate in [False, True]:
        model = GELU(approximate=approximate)

        assert torch.isfinite(model(x)).all()
