import json
import math
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from src.config import GPTConfig
from src.dataset import create_dataloader
from src.gpt import GPT
from src.trainer import Trainer
from src.training_config import TrainingConfig

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed"

SEED = 42
CONTEXT_LENGTH = 128
INTERRUPT_STEP = 10
TOTAL_STEPS = 20


def create_trainer(checkpoint_dir):
    metadata = json.loads((DATA_DIR / "metadata.json").read_text())

    model_config = GPTConfig(
        vocab_size=metadata["vocab_size"],
        max_seq_len=CONTEXT_LENGTH,
        d_model=64,
        num_heads=4,
        num_layers=2,
        expansion_factor=4,
        dropout=0.1,
    )

    training_config = TrainingConfig(
        batch_size=4,
        gradient_accumulation_steps=2,
        max_steps=TOTAL_STEPS,
        max_lr=3e-4,
        min_lr=3e-5,
        warmup_steps=5,
        eval_interval=5,
        eval_batches=3,
        log_interval=5,
        checkpoint_interval=5,
        device="cpu",
        precision="fp32",
        seed=SEED,
        checkpoint_dir=str(checkpoint_dir),
    )

    train_loader = create_dataloader(
        data_path=DATA_DIR / "train.bin",
        context_length=CONTEXT_LENGTH,
        batch_size=training_config.batch_size,
        stride=CONTEXT_LENGTH,
        dtype=metadata["dtype"],
        shuffle=True,
        drop_last=True,
    )

    val_loader = create_dataloader(
        data_path=DATA_DIR / "val.bin",
        context_length=CONTEXT_LENGTH,
        batch_size=training_config.batch_size,
        stride=CONTEXT_LENGTH,
        dtype=metadata["dtype"],
        shuffle=False,
        drop_last=False,
    )

    return Trainer(
        model=GPT(model_config),
        config=training_config,
        train_loader=train_loader,
        val_loader=val_loader,
    )


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    with tempfile.TemporaryDirectory() as directory:
        checkpoint_dir = Path(directory)

        print("\nPhase 1: Initial training\n")

        trainer = create_trainer(checkpoint_dir)

        trainer.evaluate()

        for _ in range(INTERRUPT_STEP):
            metrics = trainer.train_step()
            trainer._print_train_metrics(metrics)

        validation_metrics = trainer.evaluate()

        trainer.save_checkpoint(
            is_best=validation_metrics["is_best"],
        )

        original_weights = {
            name: tensor.detach().clone()
            for name, tensor in trainer.model.state_dict().items()
        }

        original_optimizer_state = trainer.optimizer.state_dict()

        original_tokens = trainer.tokens_seen
        original_best_loss = trainer.best_val_loss

        expected_rng = torch.randn(10)

        print("\nSimulating training interruption\n")

        del trainer

        print("\nPhase 2: Restoring checkpoint\n")

        restored = create_trainer(checkpoint_dir)

        restored.load_checkpoint()

        assert restored.global_step == INTERRUPT_STEP
        assert restored.tokens_seen == original_tokens
        assert restored.best_val_loss == original_best_loss

        assert len(restored.history["train"]) == INTERRUPT_STEP
        assert len(restored.history["validation"]) == 2

        assert restored.scaler.state_dict() == {}

        for name, tensor in restored.model.state_dict().items():
            assert torch.equal(
                tensor,
                original_weights[name],
            )

        assert torch.equal(
            torch.randn(10),
            expected_rng,
        )

        restored_optimizer_state = restored.optimizer.state_dict()

        assert (
            original_optimizer_state["param_groups"]
            == restored_optimizer_state["param_groups"]
        )

        assert (
            original_optimizer_state["state"].keys()
            == restored_optimizer_state["state"].keys()
        )

        for parameter_id, state in original_optimizer_state["state"].items():
            restored_state = restored_optimizer_state["state"][parameter_id]

            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    assert torch.equal(
                        value,
                        restored_state[key],
                    )
                else:
                    assert value == restored_state[key]

        print("Model restoration passed.")
        print("Optimizer restoration passed.")
        print("RNG restoration passed.")
        print("Training history restoration passed.")

        print("\nPhase 3: Resuming training\n")

        history = restored.train()

        assert restored.global_step == TOTAL_STEPS

        assert restored.tokens_seen == (
            restored.config.total_training_tokens(CONTEXT_LENGTH)
        )

        assert len(history["train"]) == TOTAL_STEPS

        assert all(math.isfinite(metrics["loss"]) for metrics in history["train"])

        assert restored.checkpoint_manager.has_latest()
        assert restored.checkpoint_manager.has_best()

        final_state = restored.checkpoint_manager.load_latest()

        assert final_state["global_step"] == TOTAL_STEPS

        assert final_state["tokens_seen"] == restored.tokens_seen

        print("\nSaved checkpoints:")

        for path in sorted(checkpoint_dir.glob("*.pt")):
            size_mb = path.stat().st_size / (1024**2)

            print(f"{path.name}: {size_mb:.2f} MiB")

        print("\nAll checkpoint resume verification checks passed.")


if __name__ == "__main__":
    main()
