import pytest
import torch

from src.sampler import ResumableBatchSampler


def test_sampler_length():
    sampler = ResumableBatchSampler(100, 8)

    assert len(sampler) == 12


def test_batch_size():
    sampler = ResumableBatchSampler(100, 8)

    for batch in sampler:
        assert len(batch) == 8


def test_drop_last():
    sampler = ResumableBatchSampler(10, 4, drop_last=True)

    batches = list(sampler)

    assert len(batches) == 2
    assert sum(map(len, batches)) == 8


def test_keep_last():
    sampler = ResumableBatchSampler(10, 4, drop_last=False)

    batches = list(sampler)

    assert len(batches) == 3
    assert len(batches[-1]) == 2


def test_no_shuffle():
    sampler = ResumableBatchSampler(8, 2, shuffle=False)

    assert list(sampler) == [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
    ]


def test_unique_indices():
    sampler = ResumableBatchSampler(100, 10)

    indices = [index for batch in sampler for index in batch]

    assert sorted(indices) == list(range(100))


def test_deterministic_seed():
    first = ResumableBatchSampler(100, 10, seed=42)

    second = ResumableBatchSampler(100, 10, seed=42)

    assert list(first) == list(second)


def test_different_seeds():
    first = ResumableBatchSampler(100, 10, seed=42)

    second = ResumableBatchSampler(100, 10, seed=43)

    assert list(first) != list(second)


def test_epoch_transition():
    sampler = ResumableBatchSampler(100, 10)

    first_epoch = list(sampler)

    assert sampler.epoch == 0

    second_epoch = list(sampler)

    assert sampler.epoch == 1
    assert first_epoch != second_epoch


def test_position_tracking():
    sampler = ResumableBatchSampler(100, 10)

    iterator = iter(sampler)

    next(iterator)

    assert sampler.position == 10

    next(iterator)

    assert sampler.position == 20


def test_resume_mid_epoch():
    original = ResumableBatchSampler(100, 10, seed=42)

    iterator = iter(original)

    for _ in range(3):
        next(iterator)

    state = original.state_dict()

    expected = list(iterator)

    restored = ResumableBatchSampler(100, 10, seed=999)

    restored.load_state_dict(state)

    assert list(restored) == expected


def test_resume_future_epochs():
    original = ResumableBatchSampler(100, 10, seed=42)

    iterator = iter(original)

    for _ in range(5):
        next(iterator)

    state = original.state_dict()

    expected_remaining = list(iterator)
    expected_next_epoch = list(original)

    restored = ResumableBatchSampler(100, 10, seed=999)

    restored.load_state_dict(state)

    assert list(restored) == expected_remaining

    assert list(restored) == expected_next_epoch


def test_resume_at_epoch_boundary():
    original = ResumableBatchSampler(100, 10)

    list(original)

    state = original.state_dict()

    expected = list(original)

    restored = ResumableBatchSampler(100, 10)

    restored.load_state_dict(state)

    assert list(restored) == expected


def test_global_rng_independence():
    torch.manual_seed(42)

    expected = torch.randn(10)

    torch.manual_seed(42)

    sampler = ResumableBatchSampler(100, 10)

    list(sampler)

    actual = torch.randn(10)

    assert torch.equal(actual, expected)


def test_state_independence():
    sampler = ResumableBatchSampler(100, 10)

    state = sampler.state_dict()

    state["permutation"][0] = -1

    assert sampler.permutation[0] >= 0


@pytest.mark.parametrize(
    "dataset_size,batch_size",
    [
        (0, 4),
        (-1, 4),
        (100, 0),
        (100, -1),
        (4, 8),
    ],
)
def test_invalid_configuration(dataset_size, batch_size):
    with pytest.raises(ValueError):
        ResumableBatchSampler(
            dataset_size,
            batch_size,
        )


def test_configuration_mismatch():
    original = ResumableBatchSampler(100, 10)

    restored = ResumableBatchSampler(200, 10)

    with pytest.raises(ValueError):
        restored.load_state_dict(original.state_dict())


def test_invalid_position():
    sampler = ResumableBatchSampler(100, 10)

    state = sampler.state_dict()

    state["position"] = 101

    with pytest.raises(ValueError):
        sampler.load_state_dict(state)


def test_invalid_permutation():
    sampler = ResumableBatchSampler(100, 10)

    state = sampler.state_dict()

    state["permutation"][0] = -1

    with pytest.raises(ValueError):
        sampler.load_state_dict(state)
