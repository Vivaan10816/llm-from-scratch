import json
from pathlib import Path

import numpy as np

from src.tokenizer import RegexBPETokenizer

ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data/processed"
TOKENIZER_PATH = ROOT / "artifacts/tokenizers/shakespeare.json"

EOT = "<|endoftext|>"


def prepare_split(tokenizer, split, dtype):
    text_path = PROCESSED_DIR / f"{split}.txt"
    output_path = PROCESSED_DIR / f"{split}.bin"

    text = text_path.read_text(encoding="utf-8")

    ids = tokenizer.encode(text)

    assert tokenizer.decode(ids) == text

    ids.append(tokenizer.special_tokens[EOT])

    tokens = np.asarray(ids, dtype=dtype)

    tokens.tofile(output_path)

    restored = np.memmap(
        output_path,
        dtype=dtype,
        mode="r",
    )

    assert np.array_equal(tokens, restored)

    print(f"\n{split.upper()} split")
    print(f"Characters: {len(text):,}")
    print(f"Tokens: {len(tokens):,}")
    print(f"Unique tokens: {len(np.unique(tokens)):,}")
    print(f"Data type: {tokens.dtype}")
    print(f"Minimum token ID: {tokens.min()}")
    print(f"Maximum token ID: {tokens.max()}")
    print(f"Storage size: {tokens.nbytes:,} bytes")
    print(f"Saved to: {output_path}")

    return {
        "num_characters": len(text),
        "num_tokens": len(tokens),
        "num_unique_tokens": len(np.unique(tokens)),
        "storage_bytes": tokens.nbytes,
    }


def main():
    tokenizer = RegexBPETokenizer()
    tokenizer.load(TOKENIZER_PATH)

    vocab_size = tokenizer.vocab_size

    if vocab_size <= 2**8:
        dtype = np.uint8
    elif vocab_size <= 2**16:
        dtype = np.uint16
    elif vocab_size <= 2**32:
        dtype = np.uint32
    else:
        raise ValueError("Vocabulary too large")

    print(f"Vocabulary size: {vocab_size}")
    print(f"EOT token ID: {tokenizer.special_tokens[EOT]}")
    print(f"Storage data type: {np.dtype(dtype)}")

    train_metrics = prepare_split(
        tokenizer,
        "train",
        dtype,
    )

    val_metrics = prepare_split(
        tokenizer,
        "val",
        dtype,
    )

    metadata = {
        "dataset": "tinyshakespeare",
        "tokenizer": "regex_bpe",
        "tokenizer_path": str(TOKENIZER_PATH.relative_to(ROOT)),
        "vocab_size": vocab_size,
        "eot_token_id": tokenizer.special_tokens[EOT],
        "dtype": np.dtype(dtype).name,
        "train": train_metrics,
        "val": val_metrics,
    }

    metadata_path = PROCESSED_DIR / "metadata.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"\nMetadata saved to: {metadata_path}")
    print("Dataset preparation completed successfully.")


if __name__ == "__main__":
    main()
