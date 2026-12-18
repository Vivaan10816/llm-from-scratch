import torch
import torch.nn as nn

from src.feedforward import FeedForward


def test_ffn_output_shape():
    model = FeedForward(64)
    x = torch.randn(2, 8, 64)

    assert model(x).shape == x.shape


def test_ffn_expansion_factor():
    for factor in [1, 2, 4, 8]:
        model = FeedForward(64, expansion_factor=factor)

        assert model.fc1.out_features == 64 * factor
        assert model.fc2.in_features == 64 * factor

        x = torch.randn(2, 8, 64)

        assert model(x).shape == x.shape


def test_ffn_variable_sequence_length():
    model = FeedForward(64)

    for T in [1, 8, 32, 128]:
        x = torch.randn(2, T, 64)

        assert model(x).shape == x.shape


def test_ffn_parameter_count():
    model = FeedForward(64, expansion_factor=4)

    actual = sum(p.numel() for p in model.parameters())

    assert actual == 33088


def test_ffn_gradient_flow():
    model = FeedForward(64)

    x = torch.randn(2, 8, 64, requires_grad=True)

    output = model(x)
    loss = output.square().mean()

    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


def test_ffn_numerical_correctness():
    model = FeedForward(64)

    reference = nn.Sequential(
        nn.Linear(64, 256), nn.GELU(approximate="tanh"), nn.Linear(256, 64)
    )

    x = torch.randn(2, 8, 64)

    with torch.no_grad():
        reference[0].weight.copy_(model.fc1.weight)
        reference[0].bias.copy_(model.fc1.bias)

        reference[2].weight.copy_(model.fc2.weight)
        reference[2].bias.copy_(model.fc2.bias)

        actual = model(x)
        expected = reference(x)

    torch.testing.assert_close(actual, expected)


def test_ffn_token_independence():
    model = FeedForward(64)

    x1 = torch.randn(2, 8, 64)
    x2 = x1.clone()

    x2[:, 4:, :] = torch.randn(2, 4, 64)

    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)

    torch.testing.assert_close(y1[:, :4, :], y2[:, :4, :])


def test_ffn_batch_independence():
    model = FeedForward(64)

    x1 = torch.randn(2, 8, 64)
    x2 = x1.clone()

    x2[1] = torch.randn(8, 64)

    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)

    torch.testing.assert_close(y1[0], y2[0])
