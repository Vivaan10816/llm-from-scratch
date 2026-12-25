import pytest
import torch

from src.config import GPTConfig
from src.gpt import GPT
from src.optimizer import configure_optimizer


@pytest.fixture
def model():
    return GPT(
        GPTConfig(
            vocab_size=1024,
            max_seq_len=32,
            d_model=64,
            num_heads=4,
            num_layers=2,
            dropout=0.0,
        )
    )


def test_optimizer_type(model):
    optimizer = configure_optimizer(model)

    assert isinstance(optimizer, torch.optim.AdamW)


def test_parameter_groups(model):
    optimizer = configure_optimizer(model)

    assert len(optimizer.param_groups) == 2


def test_decay_parameters(model):
    optimizer = configure_optimizer(model)

    for parameter in optimizer.param_groups[0]["params"]:
        assert parameter.ndim >= 2


def test_no_decay_parameters(model):
    optimizer = configure_optimizer(model)

    for parameter in optimizer.param_groups[1]["params"]:
        assert parameter.ndim < 2


def test_weight_decay_values(model):
    optimizer = configure_optimizer(
        model,
        weight_decay=0.1,
    )

    assert optimizer.param_groups[0]["weight_decay"] == 0.1
    assert optimizer.param_groups[1]["weight_decay"] == 0.0


def test_all_parameters_included(model):
    optimizer = configure_optimizer(model)

    expected = {id(p) for p in model.parameters() if p.requires_grad}

    actual = {id(p) for group in optimizer.param_groups for p in group["params"]}

    assert actual == expected


def test_no_duplicate_parameters(model):
    optimizer = configure_optimizer(model)

    parameters = [id(p) for group in optimizer.param_groups for p in group["params"]]

    assert len(parameters) == len(set(parameters))


def test_weight_tying(model):
    optimizer = configure_optimizer(model)

    tied_parameter = model.embedding.token_embedding.weight

    occurrences = sum(
        p is tied_parameter for group in optimizer.param_groups for p in group["params"]
    )

    assert occurrences == 1


def test_frozen_parameters(model):
    model.embedding.position_embedding.weight.requires_grad_(False)

    optimizer = configure_optimizer(model)

    parameters = {id(p) for group in optimizer.param_groups for p in group["params"]}

    assert id(model.embedding.position_embedding.weight) not in parameters


def test_learning_rate(model):
    optimizer = configure_optimizer(
        model,
        learning_rate=1e-4,
    )

    for group in optimizer.param_groups:
        assert group["lr"] == 1e-4


def test_betas(model):
    optimizer = configure_optimizer(
        model,
        betas=(0.9, 0.95),
    )

    for group in optimizer.param_groups:
        assert group["betas"] == (0.9, 0.95)


def test_optimizer_step(model):
    optimizer = configure_optimizer(model)

    x = torch.randint(0, 1024, (2, 16))
    y = torch.randint(0, 1024, (2, 16))

    before = model.embedding.token_embedding.weight.detach().clone()

    optimizer.zero_grad(set_to_none=True)

    _, loss = model(x, y)

    loss.backward()
    optimizer.step()

    after = model.embedding.token_embedding.weight.detach()

    assert torch.isfinite(after).all()
    assert not torch.equal(before, after)
