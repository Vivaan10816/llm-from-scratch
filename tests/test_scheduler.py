import pytest
import torch

from src.scheduler import WarmupCosineScheduler


@pytest.fixture
def scheduler():
    return WarmupCosineScheduler(
        max_lr=3e-4,
        min_lr=3e-5,
        warmup_steps=100,
        total_steps=2000,
    )


def test_initial_learning_rate(scheduler):
    assert scheduler.get_lr(0) == 0


def test_warmup_midpoint(scheduler):
    assert scheduler.get_lr(50) == pytest.approx(1.5e-4)


def test_warmup_end(scheduler):
    assert scheduler.get_lr(100) == pytest.approx(3e-4)


def test_cosine_midpoint(scheduler):
    assert scheduler.get_lr(1050) == pytest.approx(1.65e-4)


def test_final_learning_rate(scheduler):
    assert scheduler.get_lr(2000) == pytest.approx(3e-5)


def test_after_total_steps(scheduler):
    assert scheduler.get_lr(3000) == pytest.approx(3e-5)


def test_warmup_monotonicity(scheduler):
    rates = [scheduler.get_lr(step) for step in range(101)]

    assert all(a <= b for a, b in zip(rates, rates[1:]))


def test_decay_monotonicity(scheduler):
    rates = [scheduler.get_lr(step) for step in range(100, 2001)]

    assert all(a >= b for a, b in zip(rates, rates[1:]))


def test_learning_rate_bounds(scheduler):
    for step in range(100, 2001):
        rate = scheduler.get_lr(step)

        assert scheduler.min_lr <= rate <= scheduler.max_lr


def test_zero_warmup():
    scheduler = WarmupCosineScheduler(
        max_lr=3e-4,
        min_lr=3e-5,
        warmup_steps=0,
        total_steps=1000,
    )

    assert scheduler.get_lr(0) == pytest.approx(3e-4)


def test_invalid_max_lr():
    with pytest.raises(ValueError):
        WarmupCosineScheduler(
            max_lr=0,
            min_lr=0,
            warmup_steps=100,
            total_steps=1000,
        )


def test_invalid_min_lr():
    with pytest.raises(ValueError):
        WarmupCosineScheduler(
            max_lr=1e-4,
            min_lr=2e-4,
            warmup_steps=100,
            total_steps=1000,
        )


def test_negative_min_lr():
    with pytest.raises(ValueError):
        WarmupCosineScheduler(
            max_lr=3e-4,
            min_lr=-1e-5,
            warmup_steps=100,
            total_steps=1000,
        )


def test_invalid_warmup_steps():
    with pytest.raises(ValueError):
        WarmupCosineScheduler(
            max_lr=3e-4,
            min_lr=3e-5,
            warmup_steps=-1,
            total_steps=1000,
        )


def test_invalid_total_steps():
    with pytest.raises(ValueError):
        WarmupCosineScheduler(
            max_lr=3e-4,
            min_lr=3e-5,
            warmup_steps=100,
            total_steps=100,
        )


def test_negative_step(scheduler):
    with pytest.raises(ValueError):
        scheduler.get_lr(-1)


def test_optimizer_integration(scheduler):
    model = torch.nn.Linear(10, 10)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    learning_rate = scheduler.step(
        optimizer,
        50,
    )

    assert learning_rate == pytest.approx(1.5e-4)

    for group in optimizer.param_groups:
        assert group["lr"] == pytest.approx(learning_rate)


def test_multiple_parameter_groups(scheduler):
    model = torch.nn.Linear(10, 10)

    optimizer = torch.optim.AdamW(
        [
            {"params": [model.weight], "weight_decay": 0.1},
            {"params": [model.bias], "weight_decay": 0.0},
        ]
    )

    learning_rate = scheduler.step(
        optimizer,
        100,
    )

    for group in optimizer.param_groups:
        assert group["lr"] == pytest.approx(learning_rate)

    assert optimizer.param_groups[0]["weight_decay"] == 0.1
    assert optimizer.param_groups[1]["weight_decay"] == 0.0


def test_resume_consistency(scheduler):
    restored = WarmupCosineScheduler(
        max_lr=scheduler.max_lr,
        min_lr=scheduler.min_lr,
        warmup_steps=scheduler.warmup_steps,
        total_steps=scheduler.total_steps,
    )

    assert restored.get_lr(753) == scheduler.get_lr(753)
