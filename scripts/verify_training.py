import json
import math
from pathlib import Path

import torch

from src.config import GPTConfig
from src.dataset import create_dataloader
from src.gpt import GPT

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed"

BATCH_SIZE = 16
CONTEXT_LENGTH = 128
LEARNING_RATE = 3e-4
NUM_STEPS = 20
SEED = 42


def main():
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metadata = json.loads((DATA_DIR / "metadata.json").read_text())

    config = GPTConfig(
        vocab_size=metadata["vocab_size"],
        max_seq_len=CONTEXT_LENGTH,
        d_model=64,
        num_heads=4,
        num_layers=2,
        expansion_factor=4,
        dropout=0.1,
    )

    model = GPT(config).to(device)

    num_parameters = sum(p.numel() for p in model.parameters())

    print(f"Device: {device}")
    print(f"Model parameters: {num_parameters:,}")
    print(f"Vocabulary size: {config.vocab_size}")
    print(f"Context length: {config.max_seq_len}")
    print(f"Theoretical uniform loss: {math.log(config.vocab_size):.6f}")

    loader = create_dataloader(
        data_path=DATA_DIR / "train.bin",
        context_length=CONTEXT_LENGTH,
        batch_size=BATCH_SIZE,
        stride=CONTEXT_LENGTH,
        dtype=metadata["dtype"],
        shuffle=True,
        pin_memory=device.type == "cuda",
    )

    x, y = next(iter(loader))

    x = x.to(device)
    y = y.to(device)

    print(f"\nInput shape: {x.shape}")
    print(f"Target shape: {y.shape}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01,
    )

    model.eval()

    with torch.no_grad():
        logits, initial_loss = model(x, y)

    print(f"Logits shape: {logits.shape}")
    print(f"Initial loss: {initial_loss.item():.6f}")

    assert torch.isfinite(initial_loss)

    assert logits.shape == (
        BATCH_SIZE,
        CONTEXT_LENGTH,
        config.vocab_size,
    )

    initial_weight = model.embedding.token_embedding.weight.detach().clone()

    model.train()

    print("\nTraining on a fixed batch\n")

    for step in range(NUM_STEPS):
        optimizer.zero_grad(set_to_none=True)

        logits, loss = model(x, y)

        assert torch.isfinite(loss)

        loss.backward()

        for parameter in model.parameters():
            if parameter.grad is not None:
                assert torch.isfinite(parameter.grad).all()

        optimizer.step()

        print(
            f"Step {step + 1:02d}/{NUM_STEPS} | Loss: {loss.item():.6f}",
            flush=True,
        )

    model.eval()

    with torch.no_grad():
        _, final_loss = model(x, y)

    weight_change = (
        (model.embedding.token_embedding.weight.detach() - initial_weight)
        .abs()
        .mean()
        .item()
    )

    print(f"\nInitial loss: {initial_loss.item():.6f}")
    print(f"Final loss: {final_loss.item():.6f}")

    print(f"Loss reduction: {initial_loss.item() - final_loss.item():.6f}")

    print(f"Mean absolute embedding change: {weight_change:.8f}")

    assert weight_change > 0
    assert final_loss < initial_loss

    print("\nAll training verification checks passed.")


if __name__ == "__main__":
    main()
