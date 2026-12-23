import math

import pytest
import torch
import torch.nn.functional as F

from src.config import GPTConfig
from src.gpt import GPT


def create_model(**kwargs):
    config = GPTConfig(**kwargs)
    return GPT(config)


def test_gpt_output_shape():
    model = create_model()
    x = torch.randint(0, 1000, (2, 8))

    logits, loss = model(x)

    assert logits.shape == (2, 8, 1000)
    assert loss is None


def test_gpt_parameter_count():
    model = create_model()

    total = sum(p.numel() for p in model.parameters())

    assert total == 272256


def test_gpt_weight_tying():
    model = create_model()

    assert model.lm_head.weight is model.embedding.token_embedding.weight


def test_gpt_variable_sequence_length():
    model = create_model()
    model.eval()

    with torch.no_grad():
        for T in [1, 8, 32, 128]:
            x = torch.randint(0, 1000, (2, T))

            logits, _ = model(x)

            assert logits.shape == (2, T, 1000)


def test_gpt_max_sequence_length():
    model = create_model()
    x = torch.randint(0, 1000, (2, 129))

    with pytest.raises(ValueError):
        model(x)


def test_gpt_finite_outputs():
    model = create_model()
    x = torch.randint(0, 1000, (2, 8))

    logits, _ = model(x)

    assert torch.isfinite(logits).all()


def test_gpt_loss():
    model = create_model()

    tokens = torch.randint(0, 1000, (2, 9))

    x = tokens[:, :-1]
    targets = tokens[:, 1:]

    logits, loss = model(x, targets)

    assert loss is not None
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() > 0

    expected = F.cross_entropy(logits.reshape(-1, 1000), targets.reshape(-1))

    torch.testing.assert_close(loss, expected)


def test_gpt_initial_loss():
    torch.manual_seed(42)

    model = create_model(dropout=0.0)

    tokens = torch.randint(0, 1000, (4, 33))

    _, loss = model(tokens[:, :-1], tokens[:, 1:])

    expected = math.log(1000)

    assert abs(loss.item() - expected) < 0.5


def test_gpt_gradient_flow():
    model = create_model()

    tokens = torch.randint(0, 1000, (2, 9))

    _, loss = model(tokens[:, :-1], tokens[:, 1:])

    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


def test_gpt_causality():
    model = create_model()
    model.eval()

    x1 = torch.randint(0, 1000, (2, 8))
    x2 = x1.clone()

    # Modify future tokens
    x2[:, 4:] = (x2[:, 4:] + 1) % 1000

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    torch.testing.assert_close(logits1[:, :4, :], logits2[:, :4, :])


def test_gpt_batch_independence():
    model = create_model()
    model.eval()

    x1 = torch.randint(0, 1000, (2, 8))
    x2 = x1.clone()

    x2[1] = (x2[1] + 1) % 1000

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    torch.testing.assert_close(logits1[0], logits2[0])


def test_gpt_residual_initialization():
    torch.manual_seed(42)

    model = create_model()

    expected_std = model.config.init_std / math.sqrt(2 * model.config.num_layers)

    for block in model.blocks:
        attn_std = block.attention.out_proj.weight.std().item()

        ffn_std = block.feedforward.fc2.weight.std().item()

        assert math.isclose(attn_std, expected_std, rel_tol=0.10)

        assert math.isclose(ffn_std, expected_std, rel_tol=0.10)


def test_gpt_independent_blocks():
    model = create_model()

    first = model.blocks[0].feedforward.fc1.weight
    second = model.blocks[1].feedforward.fc1.weight

    assert first is not second
    assert first.data_ptr() != second.data_ptr()


def test_gpt_invalid_configuration():
    with pytest.raises(ValueError):
        create_model(d_model=64, num_heads=3)


def test_gpt_checkpoint_save_load(tmp_path):
    model = create_model()
    model.eval()

    x = torch.randint(0, 1000, (2, 8))

    with torch.no_grad():
        expected, _ = model(x)

    checkpoint = tmp_path / "model.pt"

    torch.save(model.state_dict(), checkpoint)

    restored = create_model()

    restored.load_state_dict(torch.load(checkpoint, weights_only=True))

    restored.eval()

    with torch.no_grad():
        actual, _ = restored(x)

    torch.testing.assert_close(actual, expected)

    assert restored.lm_head.weight is restored.embedding.token_embedding.weight


def test_gpt_optimizer_step():
    model = create_model(dropout=0.0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    tokens = torch.randint(0, 1000, (2, 9))

    initial_weights = model.embedding.token_embedding.weight.detach().clone()

    optimizer.zero_grad()

    _, loss = model(tokens[:, :-1], tokens[:, 1:])

    loss.backward()
    optimizer.step()

    updated_weights = model.embedding.token_embedding.weight

    assert not torch.equal(initial_weights, updated_weights)

    assert torch.isfinite(updated_weights).all()
