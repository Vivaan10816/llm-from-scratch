from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.sampler import ResumableBatchSampler


class GPTDataset(Dataset):
    def __init__(
        self,
        data_path: str | Path,
        context_length: int,
        stride: int = 1,
        dtype: str = "uint16",
    ):
        if context_length <= 0:
            raise ValueError("Context length must be positive")

        if stride <= 0:
            raise ValueError("Stride must be positive")

        self.data_path = Path(data_path)
        self.context_length = context_length
        self.stride = stride
        self.dtype = np.dtype(dtype)

        if not self.data_path.is_file():
            raise FileNotFoundError(self.data_path)

        if self.data_path.stat().st_size % self.dtype.itemsize != 0:
            raise ValueError("Invalid binary token file")

        num_tokens = self.data_path.stat().st_size // self.dtype.itemsize

        if num_tokens <= self.context_length:
            raise ValueError("Dataset is too small for the context length")

        self.tokens = np.memmap(
            self.data_path,
            dtype=self.dtype,
            mode="r",
        )

    def __len__(self) -> int:
        return ((len(self.tokens) - self.context_length - 1) // self.stride) + 1

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if index < 0 or index >= len(self):
            raise IndexError("Dataset index out of range")

        start = index * self.stride
        end = start + self.context_length + 1

        chunk = torch.from_numpy(self.tokens[start:end].astype(np.int64))

        x = chunk[:-1]
        y = chunk[1:]

        return x, y


def create_dataloader(
    data_path: str | Path,
    context_length: int,
    batch_size: int,
    stride: int = 1,
    dtype: str = "uint16",
    shuffle: bool = True,
    num_workers: int = 0,
    drop_last: bool = True,
    pin_memory: bool = False,
) -> DataLoader:

    dataset = GPTDataset(
        data_path=data_path,
        context_length=context_length,
        stride=stride,
        dtype=dtype,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
    )


def create_resumable_dataloader(
    data_path: str | Path,
    context_length: int,
    batch_size: int,
    stride: int = 1,
    dtype: str = "uint16",
    shuffle: bool = True,
    drop_last: bool = True,
    pin_memory: bool = False,
    seed: int = 42,
) -> DataLoader:

    dataset = GPTDataset(
        data_path=data_path,
        context_length=context_length,
        stride=stride,
        dtype=dtype,
    )

    sampler = ResumableBatchSampler(
        dataset_size=len(dataset),
        batch_size=batch_size,
        seed=seed,
        shuffle=shuffle,
        drop_last=drop_last,
    )

    generator = torch.Generator()
    generator.manual_seed(seed + 1)

    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=0,
        pin_memory=pin_memory,
        generator=generator,
    )
