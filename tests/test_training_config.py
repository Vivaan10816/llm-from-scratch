from dataclasses import asdict

import pytest

from src.training_config import TrainingConfig


def test_default_config():
    config = TrainingConfig()

    assert config.batch_size == 16
    assert config.gradient_accumulation_steps == 4
    assert config.max_steps == 1000


def test_effective_batch_size():
    config = TrainingConfig(
        batch_size=16,
        gradient_accumulation_steps=4,
    )

    assert config.effective_batch_size == 64


def test_custom_effective_batch_size():
    config = TrainingConfig(
        batch_size=8,
        gradient_accumulation_steps=8,
    )

    assert config.effective_batch_size == 64


def test_tokens_per_step():
    config = TrainingConfig()

    assert config.tokens_per_step(256) == 16384


def test_total_training_tokens():
    config = TrainingConfig()

    assert config.total_training_tokens(256) == 16384000


@pytest.mark.parametrize(
    "context_length",
    [0, -1],
)
def test_invalid_context_length(context_length):
    config = TrainingConfig()

    with pytest.raises(ValueError):
        config.tokens_per_step(context_length)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": 0},
        {"batch_size": -1},
        {"gradient_accumulation_steps": 0},
        {"max_steps": 0},
        {"warmup_steps": -1},
        {"warmup_steps": 1000},
        {"max_lr": 0},
        {"min_lr": -1},
        {"min_lr": 1},
        {"weight_decay": -0.1},
        {"betas": (1.0, 0.95)},
        {"betas": (-0.1, 0.95)},
        {"eps": 0},
        {"grad_clip": 0},
        {"eval_interval": 0},
        {"eval_batches": 0},
        {"log_interval": 0},
        {"checkpoint_interval": 0},
        {"num_workers": -1},
        {"device": "invalid"},
        {"precision": "invalid"},
        {"seed": -1},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)


@pytest.mark.parametrize(
    "device",
    ["auto", "cpu", "cuda"],
)
def test_supported_devices(device):
    config = TrainingConfig(device=device)

    assert config.device == device


@pytest.mark.parametrize(
    "precision",
    ["fp32", "fp16", "bf16"],
)
def test_supported_precisions(precision):
    config = TrainingConfig(precision=precision)

    assert config.precision == precision


def test_serialisation():
    config = TrainingConfig()

    restored = TrainingConfig(**asdict(config))

    assert restored == config


def test_custom_configuration():
    config = TrainingConfig(
        batch_size=8,
        gradient_accumulation_steps=2,
        max_steps=500,
        warmup_steps=50,
        max_lr=1e-4,
        min_lr=1e-5,
    )

    assert config.effective_batch_size == 16
    assert config.tokens_per_step(128) == 2048
    assert config.total_training_tokens(128) == 1024000
