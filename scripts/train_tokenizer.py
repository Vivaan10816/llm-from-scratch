import time
from pathlib import Path

from src.tokenizer import RegexBPETokenizer

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/raw/tinyshakespeare.txt"
PROCESSED_DIR = ROOT / "data/processed"
TOKENIZER_PATH = ROOT / "artifacts/tokenizers/shakespeare.json"

VOCAB_SIZE = 1024
TRAIN_RATIO = 0.9
EOT = "<|endoftext|>"


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)

    text = DATA_PATH.read_text(encoding="utf-8")

    split_index = int(len(text) * TRAIN_RATIO)

    train_text = text[:split_index]
    val_text = text[split_index:]

    print(f"Total characters: {len(text):,}")
    print(f"Training characters: {len(train_text):,}")
    print(f"Validation characters: {len(val_text):,}")

    tokenizer = RegexBPETokenizer()

    print("\nTraining tokenizer...", flush=True)

    start = time.perf_counter()

    tokenizer.train(
        train_text,
        vocab_size=VOCAB_SIZE - 1,
        verbose=False,
    )

    training_time = time.perf_counter() - start

    eot_id = tokenizer.register_special_token(EOT)

    print(f"Training time: {training_time:.4f}s")
    print(f"Ordinary vocabulary: {len(tokenizer.vocab)}")
    print(f"Total vocabulary: {tokenizer.vocab_size}")
    print(f"EOT token ID: {eot_id}")

    tokenizer.save(TOKENIZER_PATH)

    print(f"\nTokenizer saved to: {TOKENIZER_PATH}")

    (PROCESSED_DIR / "train.txt").write_text(train_text, encoding="utf-8")

    (PROCESSED_DIR / "val.txt").write_text(val_text, encoding="utf-8")

    for name, split in [
        ("Training", train_text),
        ("Validation", val_text),
    ]:
        start = time.perf_counter()

        ids = tokenizer.encode(split)

        encoding_time = time.perf_counter() - start

        assert tokenizer.decode(ids) == split

        num_bytes = len(split.encode("utf-8"))
        num_tokens = len(ids)

        print(f"\n{name} split")
        print(f"Bytes: {num_bytes:,}")
        print(f"Tokens: {num_tokens:,}")
        print(f"Unique tokens: {len(set(ids)):,}")
        print(f"Compression ratio: {num_bytes / num_tokens:.4f}")
        print(f"Characters per token: {len(split) / num_tokens:.4f}")
        print(f"Token reduction: {(1 - num_tokens / num_bytes) * 100:.2f}%")
        print(f"Encoding time: {encoding_time:.4f}s")

    restored = RegexBPETokenizer()
    restored.load(TOKENIZER_PATH)

    assert restored.vocab == tokenizer.vocab
    assert restored.merges == tokenizer.merges
    assert restored.special_tokens == tokenizer.special_tokens

    print("\nTokenizer verification passed.")
    print("Tokenizer training completed successfully.")


if __name__ == "__main__":
    main()
