import torch
import torch.nn as nn

from src.normalization import LayerNorm


def test_layernorm_output_shape():
    model = LayerNorm(64)
    x = torch.randn(2, 8, 64)

    output = model(x)

    assert output.shape == x.shape


def test_layernorm_mean():
    model = LayerNorm(64)
    x = torch.randn(2, 8, 64)

    output = model(x)
    mean = output.mean(dim=-1)

    torch.testing.assert_close(mean, torch.zeros_like(mean), atol=1e-6, rtol=0)


def test_layernorm_variance():
    model = LayerNorm(64)
    x = torch.randn(2, 8, 64)

    output = model(x)
    variance = output.var(dim=-1, correction=0)

    torch.testing.assert_close(variance, torch.ones_like(variance), atol=1e-4, rtol=0)


def test_layernorm_constant_input():
    model = LayerNorm(64)
    x = torch.full((2, 8, 64), 5.0)

    output = model(x)

    assert torch.isfinite(output).all()

    torch.testing.assert_close(output, torch.zeros_like(output))


def test_layernorm_gradient_flow():
    model = LayerNorm(64)
    x = torch.randn(2, 8, 64, requires_grad=True)

    output = model(x)
    loss = output.square().mean()

    loss.backward()

    assert model.gamma.grad is not None
    assert model.beta.grad is not None
    assert x.grad is not None

    assert torch.isfinite(model.gamma.grad).all()
    assert torch.isfinite(model.beta.grad).all()
    assert torch.isfinite(x.grad).all()


def test_layernorm_numerical_correctness():
    model = LayerNorm(64)
    reference = nn.LayerNorm(64, eps=model.eps)

    x = torch.randn(2, 8, 64)

    with torch.no_grad():
        model.gamma.copy_(torch.randn(64))
        model.beta.copy_(torch.randn(64))

        reference.weight.copy_(model.gamma)
        reference.bias.copy_(model.beta)

        actual = model(x)
        expected = reference(x)

    torch.testing.assert_close(actual, expected)


def test_layernorm_parameter_count():
    model = LayerNorm(64)

    actual = sum(p.numel() for p in model.parameters())

    assert actual == 128


def test_layernorm_token_independence():
    model = LayerNorm(64)

    x1 = torch.randn(2, 8, 64)
    x2 = x1.clone()

    x2[:, 4:, :] = torch.randn(2, 4, 64)

    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)

    torch.testing.assert_close(y1[:, :4, :], y2[:, :4, :])
