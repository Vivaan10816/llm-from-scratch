import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from src.config import GPTConfig
from src.dataset import (
    create_dataloader,
    create_resumable_dataloader,
)
from src.gpt import GPT
from src.trainer import Trainer
from src.training_config import TrainingConfig

SEED = 42
CONTEXT_LENGTH = 16
TOTAL_STEPS = 20
INTERRUPT_STEP = 10
VOCAB_SIZE = 128


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_trainer(data_dir, checkpoint_dir):
    model_config = GPTConfig(
        vocab_size=VOCAB_SIZE,
        max_seq_len=CONTEXT_LENGTH,
        d_model=32,
        num_heads=4,
        num_layers=2,
        expansion_factor=4,
        dropout=0.1,
    )

    training_config = TrainingConfig(
        batch_size=4,
        gradient_accumulation_steps=2,
        max_steps=TOTAL_STEPS,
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

    train_loader = create_resumable_dataloader(
        data_path=data_dir / "train.bin",
        context_length=CONTEXT_LENGTH,
        batch_size=training_config.batch_size,
        stride=CONTEXT_LENGTH,
        shuffle=True,
        seed=SEED,
    )

    val_loader = create_dataloader(
        data_path=data_dir / "val.bin",
        context_length=CONTEXT_LENGTH,
        batch_size=training_config.batch_size,
        stride=CONTEXT_LENGTH,
        shuffle=False,
        drop_last=False,
    )

    return Trainer(
        model=GPT(model_config),
        config=training_config,
        train_loader=train_loader,
        val_loader=val_loader,
    )


def run_steps(trainer, target_step):
    if trainer.global_step == 0:
        trainer.evaluate()

    while trainer.global_step < target_step:
        trainer.train_step()

        if trainer.global_step % trainer.config.eval_interval == 0:
            trainer.evaluate()


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        data_dir = root / "data"
        data_dir.mkdir()

        rng = np.random.default_rng(SEED)

        rng.integers(
            0,
            VOCAB_SIZE,
            size=1025,
            dtype=np.uint16,
        ).tofile(data_dir / "train.bin")

        rng.integers(
            0,
            VOCAB_SIZE,
            size=257,
            dtype=np.uint16,
        ).tofile(data_dir / "val.bin")

        print("\nRun A: Uninterrupted training\n")

        set_seed(SEED)

        uninterrupted = create_trainer(
            data_dir,
            root / "uninterrupted",
        )

        run_steps(uninterrupted, TOTAL_STEPS)

        print("\nRun B: Interrupted training\n")

        set_seed(SEED)

        interrupted = create_trainer(
            data_dir,
            root / "interrupted",
        )

        run_steps(interrupted, INTERRUPT_STEP)

        interrupted.save_checkpoint()

        del interrupted

        print("\nRestoring training checkpoint\n")

        resumed = create_trainer(
            data_dir,
            root / "interrupted",
        )

        resumed.load_checkpoint()

        run_steps(resumed, TOTAL_STEPS)

        print("\nComparing final model parameters\n")

        max_difference = 0.0

        for name, parameter in uninterrupted.model.state_dict().items():
            restored = resumed.model.state_dict()[name]

            difference = (parameter.float() - restored.float()).abs().max().item()

            max_difference = max(
                max_difference,
                difference,
            )

            assert torch.equal(
                parameter,
                restored,
            ), f"Parameter mismatch: {name}"

        for first, second in zip(
            uninterrupted.history["train"],
            resumed.history["train"],
            strict=True,
        ):
            for key in (
                "step",
                "loss",
                "learning_rate",
                "grad_norm",
                "tokens_seen",
            ):
                assert first[key] == second[key], f"Training metric mismatch: {key}"

        assert uninterrupted.history["validation"] == resumed.history["validation"]

        assert uninterrupted.tokens_seen == resumed.tokens_seen

        assert uninterrupted.best_val_loss == resumed.best_val_loss

        print(f"Maximum parameter difference: {max_difference:.10f}")

        print("Model parameters: IDENTICAL")
        print("Training losses: IDENTICAL")
        print("Validation losses: IDENTICAL")
        print("Gradient norms: IDENTICAL")
        print("Learning rates: IDENTICAL")
        print("Token counts: IDENTICAL")

        print("\nAll reproducibility checks passed.")


if __name__ == "__main__":
    main()
