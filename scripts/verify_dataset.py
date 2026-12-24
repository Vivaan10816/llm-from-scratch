import json
from pathlib import Path

import torch

from src.dataset import GPTDataset, create_dataloader
from src.tokenizer import RegexBPETokenizer

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
TOKENIZER_PATH = ROOT / "artifacts/tokenizers/shakespeare.json"

CONTEXT_LENGTH = 128
BATCH_SIZE = 32
STRIDE = 128


def main():
    metadata = json.loads((DATA_DIR / "metadata.json").read_text())

    tokenizer = RegexBPETokenizer()
    tokenizer.load(TOKENIZER_PATH)

    train_dataset = GPTDataset(
        data_path=DATA_DIR / "train.bin",
        context_length=CONTEXT_LENGTH,
        stride=STRIDE,
        dtype=metadata["dtype"],
    )

    val_dataset = GPTDataset(
        data_path=DATA_DIR / "val.bin",
        context_length=CONTEXT_LENGTH,
        stride=STRIDE,
        dtype=metadata["dtype"],
    )

    print(f"Training examples: {len(train_dataset):,}")
    print(f"Validation examples: {len(val_dataset):,}")

    x, y = train_dataset[0]

    print("\nIndividual example")
    print("Input shape:", x.shape)
    print("Target shape:", y.shape)
    print("Input dtype:", x.dtype)
    print("Target dtype:", y.dtype)

    assert x.shape == (CONTEXT_LENGTH,)
    assert y.shape == (CONTEXT_LENGTH,)

    assert torch.equal(x[1:], y[:-1])

    print("\nDecoded input:")
    print(tokenizer.decode(x.tolist()))

    print("\nDecoded target:")
    print(tokenizer.decode(y.tolist()))

    train_loader = create_dataloader(
        data_path=DATA_DIR / "train.bin",
        context_length=CONTEXT_LENGTH,
        batch_size=BATCH_SIZE,
        stride=STRIDE,
        dtype=metadata["dtype"],
        shuffle=True,
    )

    val_loader = create_dataloader(
        data_path=DATA_DIR / "val.bin",
        context_length=CONTEXT_LENGTH,
        batch_size=BATCH_SIZE,
        stride=STRIDE,
        dtype=metadata["dtype"],
        shuffle=False,
        drop_last=False,
    )

    x_batch, y_batch = next(iter(train_loader))

    print("\nTraining batch")
    print("Input shape:", x_batch.shape)
    print("Target shape:", y_batch.shape)

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    assert x_batch.shape == (
        BATCH_SIZE,
        CONTEXT_LENGTH,
    )

    assert y_batch.shape == (
        BATCH_SIZE,
        CONTEXT_LENGTH,
    )

    assert torch.equal(
        x_batch[:, 1:],
        y_batch[:, :-1],
    )

    assert x_batch.min() >= 0
    assert y_batch.min() >= 0
    assert x_batch.max() < tokenizer.vocab_size
    assert y_batch.max() < tokenizer.vocab_size

    print("\nAll dataset verification checks passed.")


if __name__ == "__main__":
    main()
