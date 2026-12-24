import time
from pathlib import Path

from src.tokenizer import RegexBPETokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/raw/tinyshakespeare.txt"

SUBSET_SIZES = [1000, 10000, 50000, 100000]
VOCAB_SIZE = 1023


def main():
    text = DATA_PATH.read_text(encoding="utf-8")

    train_text = text[: int(0.9 * len(text))]

    for size in SUBSET_SIZES:
        subset = train_text[:size]

        tokenizer = RegexBPETokenizer()

        start = time.perf_counter()

        tokenizer.train(
            subset,
            vocab_size=VOCAB_SIZE,
        )

        train_time = time.perf_counter() - start

        start = time.perf_counter()

        ids = tokenizer.encode(subset)

        encode_time = time.perf_counter() - start

        assert tokenizer.decode(ids) == subset

        num_bytes = len(subset.encode("utf-8"))

        print(
            f"Characters: {len(subset):8d} | "
            f"Vocab: {tokenizer.vocab_size:5d} | "
            f"Train: {train_time:9.4f}s | "
            f"Encode: {encode_time:9.4f}s | "
            f"CR: {num_bytes / len(ids):.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
