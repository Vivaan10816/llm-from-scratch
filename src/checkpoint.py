import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

CHECKPOINT_VERSION = 1


def capture_rng_state() -> dict:
    numpy_state = np.random.get_state()

    return {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch": torch.get_rng_state(),
        "cuda": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
    }


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])

    numpy_state = state["numpy"]

    np.random.set_state(
        (
            numpy_state["algorithm"],
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            numpy_state["position"],
            numpy_state["has_gauss"],
            numpy_state["cached_gaussian"],
        )
    )

    torch.set_rng_state(state["torch"].cpu())

    if state["cuda"] is not None and torch.cuda.is_available():
        for index, cuda_state in enumerate(state["cuda"][: torch.cuda.device_count()]):
            torch.cuda.set_rng_state(
                cuda_state.cpu(),
                device=index,
            )


class CheckpointManager:
    def __init__(self, checkpoint_dir: str | Path):
        self.checkpoint_dir = Path(checkpoint_dir)

        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    def _atomic_save(
        self,
        state: dict,
        path: Path,
    ) -> None:
        fd, temporary_path = tempfile.mkstemp(
            dir=path.parent,
            suffix=".tmp",
        )

        os.close(fd)

        temporary_path = Path(temporary_path)

        try:
            torch.save(state, temporary_path)

            os.replace(temporary_path, path)

        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def save(
        self,
        state: dict,
        step: int,
        is_best: bool = False,
        save_periodic: bool = True,
    ) -> dict:
        if step < 0:
            raise ValueError("Step cannot be negative")

        state = {
            **state,
            "checkpoint_version": CHECKPOINT_VERSION,
        }

        saved_paths = {}

        latest_path = self.checkpoint_dir / "latest.pt"

        self._atomic_save(state, latest_path)

        saved_paths["latest"] = latest_path

        if save_periodic:
            periodic_path = self.checkpoint_dir / f"step_{step:08d}.pt"

            self._atomic_save(state, periodic_path)

            saved_paths["periodic"] = periodic_path

        if is_best:
            best_path = self.checkpoint_dir / "best.pt"

            self._atomic_save(state, best_path)

            saved_paths["best"] = best_path

        return saved_paths

    def load(
        self,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> dict:
        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        state = torch.load(
            path,
            map_location=map_location,
            weights_only=True,
        )

        if state.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise ValueError("Unsupported checkpoint version")

        return state

    def load_latest(
        self,
        map_location: str | torch.device = "cpu",
    ) -> dict:
        return self.load(
            self.checkpoint_dir / "latest.pt",
            map_location=map_location,
        )

    def load_best(
        self,
        map_location: str | torch.device = "cpu",
    ) -> dict:
        return self.load(
            self.checkpoint_dir / "best.pt",
            map_location=map_location,
        )

    def has_latest(self) -> bool:
        return (self.checkpoint_dir / "latest.pt").is_file()

    def has_best(self) -> bool:
        return (self.checkpoint_dir / "best.pt").is_file()

    def list_checkpoints(self) -> list[Path]:
        return sorted(self.checkpoint_dir.glob("step_*.pt"))
