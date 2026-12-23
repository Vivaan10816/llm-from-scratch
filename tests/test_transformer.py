import torch
import torch.nn as nn

from src.transformer import TransformerBlock


def create_block(dropout=0.0):
    return TransformerBlock(
        d_model=64, num_heads=4, max_seq_len=128, expansion_factor=4, dropout=dropout
    )


def test_transformer_output_shape():
    model = create_block()
    x = torch.randn(2, 8, 64)

    assert model(x).shape == x.shape


def test_transformer_variable_sequence_length():
    model = create_block()

    for T in [1, 8, 32, 128]:
        x = torch.randn(2, T, 64)

        assert model(x).shape == x.shape


def test_transformer_parameter_count():
    model = create_block()

    total = sum(p.numel() for p in model.parameters())

    assert total == 49984


def test_transformer_finite_output():
    model = create_block()
    x = torch.randn(2, 8, 64)

    output = model(x)

    assert torch.isfinite(output).all()


def test_transformer_gradient_flow():
    model = create_block()

    x = torch.randn(2, 8, 64, requires_grad=True)

    output = model(x)
    loss = output.square().mean()

    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0

    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


def test_transformer_causality():
    model = create_block()
    model.eval()

    x1 = torch.randn(2, 8, 64)
    x2 = x1.clone()

    # Modify only future tokens
    x2[:, 4:, :] = torch.randn(2, 4, 64)

    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)

    # Earlier outputs must remain unchanged
    torch.testing.assert_close(y1[:, :4, :], y2[:, :4, :])


def test_transformer_batch_independence():
    model = create_block()
    model.eval()

    x1 = torch.randn(2, 8, 64)
    x2 = x1.clone()

    x2[1] = torch.randn(8, 64)

    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)

    torch.testing.assert_close(y1[0], y2[0])


def test_transformer_residual_connection():
    model = create_block()
    model.eval()

    # Disable both residual transformations
    with torch.no_grad():
        for param in model.attention.parameters():
            param.zero_()

        for param in model.feedforward.parameters():
            param.zero_()

    x = torch.randn(2, 8, 64)

    with torch.no_grad():
        output = model(x)

    torch.testing.assert_close(output, x)


def test_transformer_prenorm_correctness():
    model = create_block()
    model.eval()

    x = torch.randn(2, 8, 64)

    with torch.no_grad():
        residual = x + model.attention(model.norm1(x))

        expected = residual + model.feedforward(model.norm2(residual))

        actual = model(x)

    torch.testing.assert_close(actual, expected)


def test_transformer_dropout_training():
    torch.manual_seed(42)

    model = create_block(dropout=0.5)
    model.train()

    x = torch.randn(2, 8, 64)

    with torch.no_grad():
        y1 = model(x)
        y2 = model(x)

    assert not torch.allclose(y1, y2)


def test_transformer_dropout_inference():
    model = create_block(dropout=0.5)
    model.eval()

    x = torch.randn(2, 8, 64)

    with torch.no_grad():
        y1 = model(x)
        y2 = model(x)

    torch.testing.assert_close(y1, y2)


def test_transformer_stacking():
    model = nn.Sequential(*[create_block() for _ in range(6)])

    x = torch.randn(2, 8, 64, requires_grad=True)

    output = model(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()

    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
