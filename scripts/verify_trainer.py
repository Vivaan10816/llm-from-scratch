import json
import math
from pathlib import Path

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


def main():
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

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
        gradient_accumulation_steps=4,
        max_steps=50,
        max_lr=3e-4,
        min_lr=3e-5,
        warmup_steps=5,
        grad_clip=1.0,
        eval_interval=10,
        eval_batches=5,
        log_interval=5,
        device="auto",
        precision="fp32",
        seed=SEED,
    )

    train_loader = create_dataloader(
        data_path=DATA_DIR / "train.bin",
        context_length=CONTEXT_LENGTH,
        batch_size=training_config.batch_size,
        stride=CONTEXT_LENGTH,
        dtype=metadata["dtype"],
        shuffle=True,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = create_dataloader(
        data_path=DATA_DIR / "val.bin",
        context_length=CONTEXT_LENGTH,
        batch_size=16,
        stride=CONTEXT_LENGTH,
        dtype=metadata["dtype"],
        shuffle=False,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
    )

    model = GPT(model_config)

    trainer = Trainer(
        model=model,
        config=training_config,
        train_loader=train_loader,
        val_loader=val_loader,
    )

    history = trainer.train()

    initial_val_loss = history["validation"][0]["loss"]
    final_val_loss = history["validation"][-1]["loss"]

    print(f"\nInitial validation loss: {initial_val_loss:.4f}")
    print(f"Final validation loss: {final_val_loss:.4f}")

    print(f"Validation loss reduction: {initial_val_loss - final_val_loss:.4f}")

    assert trainer.global_step == training_config.max_steps

    assert len(history["train"]) == training_config.max_steps

    assert len(history["validation"]) == 6

    assert trainer.tokens_seen == 102400

    assert trainer.tokens_seen == training_config.total_training_tokens(CONTEXT_LENGTH)

    assert all(math.isfinite(metrics["loss"]) for metrics in history["train"])

    assert all(math.isfinite(metrics["loss"]) for metrics in history["validation"])

    assert all(math.isfinite(metrics["grad_norm"]) for metrics in history["train"])

    assert all(metrics["grad_norm"] >= 0 for metrics in history["train"])

    final_grad_norm = torch.sqrt(
        sum(
            parameter.grad.detach().float().pow(2).sum()
            for parameter in model.parameters()
            if parameter.grad is not None
        )
    ).item()

    assert final_grad_norm <= training_config.grad_clip + 1e-5

    print(f"Final clipped gradient norm: {final_grad_norm:.6f}")

    if trainer.device.type == "cpu":
        assert trainer.precision == "fp32"
        assert not trainer.scaler.is_enabled()

    elif trainer.precision == "fp16":
        assert trainer.scaler.is_enabled()

    assert all(metrics["grad_scale"] > 0 for metrics in history["train"])

    assert trainer.skipped_steps >= 0
    assert trainer.skipped_tokens >= 0

    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())

    print("\nAll trainer verification checks passed.")


if __name__ == "__main__":
    main()
