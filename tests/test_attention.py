import torch

from src.attention import CausalSelfAttention, MultiHeadCausalSelfAttention


def test_output_shape():
    model = CausalSelfAttention(64, 32, 128)
    x = torch.randn(2, 8, 64)

    output = model(x)

    assert output.shape == x.shape


def test_variable_sequence_length():
    model = CausalSelfAttention(64, 32, 128)

    for T in [1, 8, 16, 64, 128]:
        x = torch.randn(2, T, 64)
        output = model(x)

        assert output.shape == x.shape


def test_causal_invariance():
    model = CausalSelfAttention(64, 32, 128)
    model.eval()

    x1 = torch.randn(2, 8, 64)
    x2 = x1.clone()

    # Modify the future tokens
    x2[:, 4:, :] = torch.randn(2, 4, 64)

    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)

    assert torch.allclose(y1[:, :4, :], y2[:, :4, :], atol=1e-6)


def test_gradient_flow():
    model = CausalSelfAttention(64, 32, 128)

    x = torch.randn(2, 8, 64)

    output = model(x)
    loss = output.square().mean()

    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert param.grad.abs().sum() > 0, name


import torch.nn.functional as F


def test_numerical_correctness():
    model = CausalSelfAttention(64, 32, 128)
    x = torch.randn(2, 8, 64)

    with torch.no_grad():
        actual = model(x)

        Q = model.q_proj(x)
        K = model.k_proj(x)
        V = model.v_proj(x)

        expected = F.scaled_dot_product_attention(Q, K, V, is_causal=True)

        expected = model.out_proj(expected)

    torch.testing.assert_close(actual, expected)


def test_mha_output_shape():
    model = MultiHeadCausalSelfAttention(64, 4, 128)
    x = torch.randn(2, 8, 64)

    output = model(x)

    assert output.shape == x.shape


def test_mha_variable_heads():
    x = torch.randn(2, 8, 64)

    for num_heads in [1, 2, 4, 8, 16, 32, 64]:
        model = MultiHeadCausalSelfAttention(64, num_heads, 128)

        output = model(x)

        assert output.shape == x.shape


def test_mha_variable_sequence_length():
    model = MultiHeadCausalSelfAttention(64, 4, 128)

    for T in [1, 8, 16, 64, 128]:
        x = torch.randn(2, T, 64)

        output = model(x)

        assert output.shape == x.shape


def test_mha_causal_invariance():
    model = MultiHeadCausalSelfAttention(64, 4, 128)
    model.eval()

    x1 = torch.randn(2, 8, 64)
    x2 = x1.clone()

    x2[:, 4:, :] = torch.randn(2, 4, 64)

    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)

    torch.testing.assert_close(y1[:, :4, :], y2[:, :4, :])


def test_mha_gradient_flow():
    model = MultiHeadCausalSelfAttention(64, 4, 128)

    x = torch.randn(2, 8, 64)

    output = model(x)
    loss = output.square().mean()

    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


def test_mha_numerical_correctness():
    model = MultiHeadCausalSelfAttention(64, 4, 128)

    x = torch.randn(2, 8, 64)

    B, T, C = x.shape
    H = model.num_heads
    D = model.d_head

    with torch.no_grad():
        actual = model(x)

        Q = model.q_proj(x).view(B, T, H, D).transpose(1, 2)
        K = model.k_proj(x).view(B, T, H, D).transpose(1, 2)
        V = model.v_proj(x).view(B, T, H, D).transpose(1, 2)

        expected = F.scaled_dot_product_attention(Q, K, V, is_causal=True)

        expected = expected.transpose(1, 2)
        expected = expected.contiguous().view(B, T, C)

        expected = model.out_proj(expected)

    torch.testing.assert_close(actual, expected)


def test_mha_parameter_count():
    d_model = 64

    expected = 4 * d_model**2 + 4 * d_model

    for num_heads in [1, 2, 4, 8, 16]:
        model = MultiHeadCausalSelfAttention(d_model, num_heads, 128)

        actual = sum(p.numel() for p in model.parameters())

        assert actual == expected
