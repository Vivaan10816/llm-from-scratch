import pytest
import torch

from src.embeddings import GPTEmbedding


def create_embedding(dropout=0.0):
    return GPTEmbedding(vocab_size=1000, d_model=64, max_seq_len=128, dropout=dropout)


def test_embedding_output_shape():
    model = create_embedding()
    x = torch.randint(0, 1000, (2, 8))

    assert model(x).shape == (2, 8, 64)


def test_embedding_parameter_count():
    model = create_embedding()

    total = sum(p.numel() for p in model.parameters())

    assert total == 72192


def test_embedding_variable_sequence_length():
    model = create_embedding()

    for T in [1, 8, 32, 128]:
        x = torch.randint(0, 1000, (2, T))

        assert model(x).shape == (2, T, 64)


def test_embedding_max_sequence_length():
    model = create_embedding()

    x = torch.randint(0, 1000, (2, 129))

    with pytest.raises(ValueError):
        model(x)


def test_embedding_numerical_correctness():
    model = create_embedding()

    x = torch.randint(0, 1000, (2, 8))
    positions = torch.arange(8)

    with torch.no_grad():
        expected = (
            model.token_embedding.weight[x] + model.position_embedding.weight[positions]
        )

        actual = model(x)

    torch.testing.assert_close(actual, expected)


def test_embedding_positional_information():
    model = create_embedding()

    # Same token at different positions
    x = torch.full((1, 8), 42, dtype=torch.long)

    with torch.no_grad():
        output = model(x)

    assert not torch.allclose(output[:, 0, :], output[:, 1, :])


def test_embedding_gradient_flow():
    model = create_embedding()

    x = torch.randint(0, 1000, (2, 8))

    output = model(x)
    loss = output.square().mean()

    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert param.grad.abs().sum() > 0, name


def test_embedding_unused_token_gradients():
    model = create_embedding()

    x = torch.tensor([[1, 2, 3, 4]])

    model(x).sum().backward()

    grad = model.token_embedding.weight.grad

    # Used tokens receive gradients
    assert torch.all(grad[1:5] != 0)

    # Unused tokens receive zero gradients
    assert torch.all(grad[5:] == 0)
    assert torch.all(grad[0] == 0)


def test_embedding_dropout_training():
    torch.manual_seed(42)

    model = create_embedding(dropout=0.5)
    model.train()

    x = torch.randint(0, 1000, (2, 8))

    with torch.no_grad():
        y1 = model(x)
        y2 = model(x)

    assert not torch.allclose(y1, y2)


def test_embedding_dropout_inference():
    model = create_embedding(dropout=0.5)
    model.eval()

    x = torch.randint(0, 1000, (2, 8))

    with torch.no_grad():
        y1 = model(x)
        y2 = model(x)

    torch.testing.assert_close(y1, y2)
