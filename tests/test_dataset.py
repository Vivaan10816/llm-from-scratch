import numpy as np
import pytest
import torch

from src.dataset import GPTDataset, create_dataloader


@pytest.fixture
def token_file(tmp_path):
    path = tmp_path / "tokens.bin"
    tokens = np.arange(100, dtype=np.uint16)
    tokens.tofile(path)
    return path


def test_dataset_length(token_file):
    dataset = GPTDataset(token_file, context_length=8)

    assert len(dataset) == 92


@pytest.mark.parametrize(
    "context_length,stride,expected",
    [
        (8, 1, 92),
        (8, 2, 46),
        (8, 8, 12),
        (16, 1, 84),
        (16, 16, 6),
        (99, 1, 1),
    ],
)
def test_dataset_length_with_stride(token_file, context_length, stride, expected):
    dataset = GPTDataset(
        token_file,
        context_length=context_length,
        stride=stride,
    )

    assert len(dataset) == expected


def test_input_target_shapes(token_file):
    dataset = GPTDataset(token_file, context_length=8)

    x, y = dataset[0]

    assert x.shape == (8,)
    assert y.shape == (8,)


def test_tensor_dtype(token_file):
    dataset = GPTDataset(token_file, context_length=8)

    x, y = dataset[0]

    assert x.dtype == torch.long
    assert y.dtype == torch.long


def test_first_example(token_file):
    dataset = GPTDataset(token_file, context_length=4)

    x, y = dataset[0]

    assert torch.equal(x, torch.tensor([0, 1, 2, 3]))
    assert torch.equal(y, torch.tensor([1, 2, 3, 4]))


def test_last_example(token_file):
    dataset = GPTDataset(token_file, context_length=4)

    x, y = dataset[len(dataset) - 1]

    assert torch.equal(x, torch.tensor([95, 96, 97, 98]))
    assert torch.equal(y, torch.tensor([96, 97, 98, 99]))


def test_stride(token_file):
    dataset = GPTDataset(
        token_file,
        context_length=4,
        stride=4,
    )

    x, y = dataset[2]

    assert torch.equal(x, torch.tensor([8, 9, 10, 11]))
    assert torch.equal(y, torch.tensor([9, 10, 11, 12]))


def test_target_alignment(token_file):
    dataset = GPTDataset(token_file, context_length=8)

    for index in range(len(dataset)):
        x, y = dataset[index]

        assert torch.equal(x[1:], y[:-1])


def test_memory_mapping(token_file):
    dataset = GPTDataset(token_file, context_length=8)

    assert isinstance(dataset.tokens, np.memmap)
    assert dataset.tokens.mode == "r"


def test_dataset_does_not_modify_file(token_file):
    original = token_file.read_bytes()

    dataset = GPTDataset(token_file, context_length=8)

    x, _ = dataset[0]

    x[0] = 999

    assert token_file.read_bytes() == original


def test_invalid_context_length(token_file):
    with pytest.raises(ValueError):
        GPTDataset(token_file, context_length=0)


def test_negative_context_length(token_file):
    with pytest.raises(ValueError):
        GPTDataset(token_file, context_length=-1)


def test_invalid_stride(token_file):
    with pytest.raises(ValueError):
        GPTDataset(
            token_file,
            context_length=8,
            stride=0,
        )


def test_negative_stride(token_file):
    with pytest.raises(ValueError):
        GPTDataset(
            token_file,
            context_length=8,
            stride=-1,
        )


def test_dataset_too_small(token_file):
    with pytest.raises(ValueError):
        GPTDataset(token_file, context_length=100)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        GPTDataset(
            tmp_path / "missing.bin",
            context_length=8,
        )


def test_empty_file(tmp_path):
    path = tmp_path / "empty.bin"
    path.touch()

    with pytest.raises(ValueError):
        GPTDataset(path, context_length=8)


def test_invalid_binary_file(tmp_path):
    path = tmp_path / "invalid.bin"
    path.write_bytes(b"\x01\x02\x03")

    with pytest.raises(ValueError):
        GPTDataset(
            path,
            context_length=1,
            dtype="uint16",
        )


def test_invalid_index(token_file):
    dataset = GPTDataset(token_file, context_length=8)

    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_negative_index(token_file):
    dataset = GPTDataset(token_file, context_length=8)

    with pytest.raises(IndexError):
        dataset[-1]


@pytest.mark.parametrize(
    "dtype",
    ["uint8", "uint16", "uint32"],
)
def test_supported_storage_dtypes(tmp_path, dtype):
    path = tmp_path / "tokens.bin"

    np.arange(100, dtype=dtype).tofile(path)

    dataset = GPTDataset(
        path,
        context_length=8,
        dtype=dtype,
    )

    x, y = dataset[0]

    assert x.dtype == torch.long
    assert y.dtype == torch.long

    assert torch.equal(x, torch.arange(8))
    assert torch.equal(y, torch.arange(1, 9))


def test_dataloader_batch_shape(token_file):
    loader = create_dataloader(
        token_file,
        context_length=8,
        batch_size=4,
    )

    x, y = next(iter(loader))

    assert x.shape == (4, 8)
    assert y.shape == (4, 8)


def test_dataloader_alignment(token_file):
    loader = create_dataloader(
        token_file,
        context_length=8,
        batch_size=4,
    )

    x, y = next(iter(loader))

    assert torch.equal(x[:, 1:], y[:, :-1])


def test_dataloader_no_shuffle(token_file):
    loader = create_dataloader(
        token_file,
        context_length=4,
        batch_size=2,
        stride=4,
        shuffle=False,
    )

    x, y = next(iter(loader))

    assert torch.equal(
        x,
        torch.tensor(
            [
                [0, 1, 2, 3],
                [4, 5, 6, 7],
            ]
        ),
    )

    assert torch.equal(
        y,
        torch.tensor(
            [
                [1, 2, 3, 4],
                [5, 6, 7, 8],
            ]
        ),
    )


def test_dataloader_drop_last(token_file):
    loader = create_dataloader(
        token_file,
        context_length=8,
        batch_size=10,
        shuffle=False,
        drop_last=True,
    )

    assert len(loader) == 9

    for x, y in loader:
        assert x.shape == (10, 8)
        assert y.shape == (10, 8)


def test_dataloader_keep_last(token_file):
    loader = create_dataloader(
        token_file,
        context_length=8,
        batch_size=10,
        shuffle=False,
        drop_last=False,
    )

    batches = list(loader)

    assert len(batches) == 10

    x, y = batches[-1]

    assert x.shape == (2, 8)
    assert y.shape == (2, 8)
