import torch
from torch.utils.data import Sampler


class ResumableBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        seed: int = 42,
        shuffle: bool = True,
        drop_last: bool = True,
    ):
        if dataset_size <= 0:
            raise ValueError("Dataset size must be positive")

        if batch_size <= 0:
            raise ValueError("Batch size must be positive")

        if drop_last and dataset_size < batch_size:
            raise ValueError("Dataset is smaller than batch size")

        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

        self.epoch = 0
        self.position = 0

        self.permutation = self._generate_permutation()

    def _generate_permutation(self) -> torch.Tensor:
        if self.shuffle:
            return torch.randperm(
                self.dataset_size,
                generator=self.generator,
            )

        return torch.arange(self.dataset_size)

    @property
    def usable_size(self) -> int:
        if self.drop_last:
            return (self.dataset_size // self.batch_size) * self.batch_size

        return self.dataset_size

    def __len__(self) -> int:
        if self.drop_last:
            return self.dataset_size // self.batch_size

        return (self.dataset_size + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self.position >= self.usable_size:
            self.epoch += 1
            self.position = 0
            self.permutation = self._generate_permutation()

        while self.position < self.usable_size:
            start = self.position

            end = min(
                start + self.batch_size,
                self.usable_size,
            )

            batch = self.permutation[start:end].tolist()

            self.position = end

            yield batch

    def state_dict(self) -> dict:
        return {
            "dataset_size": self.dataset_size,
            "batch_size": self.batch_size,
            "shuffle": self.shuffle,
            "drop_last": self.drop_last,
            "epoch": self.epoch,
            "position": self.position,
            "permutation": self.permutation.clone(),
            "generator_state": self.generator.get_state(),
        }

    def load_state_dict(self, state: dict) -> None:
        for key in (
            "dataset_size",
            "batch_size",
            "shuffle",
            "drop_last",
        ):
            if getattr(self, key) != state[key]:
                raise ValueError(f"Sampler configuration mismatch: {key}")

        position = state["position"]
        epoch = state["epoch"]
        permutation = state["permutation"].cpu()

        if not 0 <= position <= self.usable_size:
            raise ValueError("Invalid sampler position")

        if position != self.usable_size and position % self.batch_size != 0:
            raise ValueError("Invalid batch boundary")

        if epoch < 0:
            raise ValueError("Invalid epoch")

        if permutation.shape != (self.dataset_size,):
            raise ValueError("Invalid permutation shape")

        if permutation.dtype != torch.long:
            raise ValueError("Invalid permutation dtype")

        if not torch.equal(
            permutation.sort().values,
            torch.arange(self.dataset_size),
        ):
            raise ValueError("Invalid permutation values")

        self.epoch = epoch
        self.position = position
        self.permutation = permutation.clone()

        self.generator.set_state(state["generator_state"].cpu())
