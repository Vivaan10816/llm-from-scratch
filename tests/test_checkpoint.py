import random

import numpy as np
import pytest
import torch

from src.checkpoint import (
    CHECKPOINT_VERSION,
    CheckpointManager,
    capture_rng_state,
    restore_rng_state,
)


@pytest.fixture
def manager(tmp_path):
    return CheckpointManager(tmp_path / "checkpoints")


@pytest.fixture
def sample_state():
    return {
        "global_step": 100,
        "tokens_seen": 102400,
        "best_val_loss": 4.5,
        "model": {
            "weight": torch.randn(4, 4),
            "bias": torch.randn(4),
        },
    }


def test_checkpoint_directory_creation(manager):
    assert manager.checkpoint_dir.is_dir()


def test_save_latest(manager, sample_state):
    manager.save(sample_state, step=100)

    assert manager.has_latest()


def test_save_periodic(manager, sample_state):
    manager.save(sample_state, step=100)

    path = manager.checkpoint_dir / "step_00000100.pt"

    assert path.is_file()


def test_save_best(manager, sample_state):
    manager.save(
        sample_state,
        step=100,
        is_best=True,
    )

    assert manager.has_best()


def test_no_best_checkpoint(manager, sample_state):
    manager.save(sample_state, step=100)

    assert not manager.has_best()


def test_disable_periodic_checkpoint(manager, sample_state):
    manager.save(
        sample_state,
        step=100,
        save_periodic=False,
    )

    assert manager.has_latest()
    assert len(manager.list_checkpoints()) == 0


def test_load_latest(manager, sample_state):
    manager.save(sample_state, step=100)

    restored = manager.load_latest()

    assert restored["global_step"] == 100
    assert restored["tokens_seen"] == 102400
    assert restored["best_val_loss"] == 4.5


def test_model_tensor_restoration(manager, sample_state):
    manager.save(sample_state, step=100)

    restored = manager.load_latest()

    assert torch.equal(
        restored["model"]["weight"],
        sample_state["model"]["weight"],
    )

    assert torch.equal(
        restored["model"]["bias"],
        sample_state["model"]["bias"],
    )


def test_load_best(manager, sample_state):
    manager.save(
        sample_state,
        step=100,
        is_best=True,
    )

    restored = manager.load_best()

    assert restored["global_step"] == 100


def test_latest_overwrite(manager, sample_state):
    manager.save(sample_state, step=100)

    sample_state["global_step"] = 200

    manager.save(sample_state, step=200)

    restored = manager.load_latest()

    assert restored["global_step"] == 200


def test_best_checkpoint_preserved(manager, sample_state):
    manager.save(
        sample_state,
        step=100,
        is_best=True,
    )

    sample_state["global_step"] = 200

    manager.save(
        sample_state,
        step=200,
        is_best=False,
    )

    assert manager.load_latest()["global_step"] == 200
    assert manager.load_best()["global_step"] == 100


def test_checkpoint_listing(manager, sample_state):
    for step in [300, 100, 200]:
        manager.save(sample_state, step=step)

    paths = manager.list_checkpoints()

    assert [path.name for path in paths] == [
        "step_00000100.pt",
        "step_00000200.pt",
        "step_00000300.pt",
    ]


def test_checkpoint_version(manager, sample_state):
    manager.save(sample_state, step=100)

    restored = manager.load_latest()

    assert restored["checkpoint_version"] == CHECKPOINT_VERSION


def test_invalid_checkpoint_version(manager):
    path = manager.checkpoint_dir / "invalid.pt"

    torch.save(
        {"checkpoint_version": 999},
        path,
    )

    with pytest.raises(ValueError):
        manager.load(path)


def test_missing_checkpoint(manager):
    with pytest.raises(FileNotFoundError):
        manager.load_latest()


def test_negative_step(manager, sample_state):
    with pytest.raises(ValueError):
        manager.save(sample_state, step=-1)


def test_no_temporary_files(manager, sample_state):
    manager.save(sample_state, step=100)

    assert not list(manager.checkpoint_dir.glob("*.tmp"))


def test_atomic_save_failure(manager, sample_state, monkeypatch):
    manager.save(sample_state, step=100)

    def failing_save(state, path):
        raise RuntimeError("Simulated write failure")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", failing_save)

        with pytest.raises(RuntimeError):
            manager.save(sample_state, step=200)

    restored = manager.load_latest()

    assert restored["global_step"] == 100

    assert not list(manager.checkpoint_dir.glob("*.tmp"))


def test_python_rng_restoration():
    random.seed(42)

    state = capture_rng_state()

    expected = [random.random() for _ in range(10)]

    restore_rng_state(state)

    actual = [random.random() for _ in range(10)]

    assert actual == expected


def test_numpy_rng_restoration():
    np.random.seed(42)

    state = capture_rng_state()

    expected = np.random.rand(10)

    restore_rng_state(state)

    actual = np.random.rand(10)

    assert np.array_equal(actual, expected)


def test_torch_rng_restoration():
    torch.manual_seed(42)

    state = capture_rng_state()

    expected = torch.randn(10)

    restore_rng_state(state)

    actual = torch.randn(10)

    assert torch.equal(actual, expected)


def test_rng_checkpoint_roundtrip(manager):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    manager.save(
        {"rng_state": capture_rng_state()},
        step=0,
    )

    expected_python = random.random()
    expected_numpy = np.random.rand(10)
    expected_torch = torch.randn(10)

    restored = manager.load_latest()

    restore_rng_state(restored["rng_state"])

    assert random.random() == expected_python

    assert np.array_equal(
        np.random.rand(10),
        expected_numpy,
    )

    assert torch.equal(
        torch.randn(10),
        expected_torch,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_cuda_rng_restoration():
    torch.cuda.manual_seed_all(42)

    state = capture_rng_state()

    expected = torch.randn(10, device="cuda")

    restore_rng_state(state)

    actual = torch.randn(10, device="cuda")

    assert torch.equal(actual, expected)
