import json
from pathlib import Path

import regex

GPT2_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d"
    r"| ?\p{L}+"
    r"| ?\p{N}+"
    r"| ?[^\s\p{L}\p{N}]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def get_stats(
    ids: list[int], counts: dict[tuple[int, int], int] | None = None
) -> dict[tuple[int, int], int]:

    if counts is None:
        counts = {}

    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1

    return counts


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:

    merged = []
    i = 0

    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            merged.append(new_id)
            i += 2

        else:
            merged.append(ids[i])
            i += 1

    return merged


class BPETokenizer:
    def __init__(self):

        self.merges: dict[tuple[int, int], int] = {}

        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:

        if vocab_size < 256:
            raise ValueError("Vocabulary size must be at least 256")

        # Reset tokenizer state
        self.merges = {}

        self.vocab = {i: bytes([i]) for i in range(256)}

        # Convert text to UTF-8 byte IDs
        ids = list(text.encode("utf-8"))

        num_merges = vocab_size - 256

        for i in range(num_merges):
            # Count adjacent token pairs
            stats = get_stats(ids)

            # Stop if no more pairs exist
            if not stats:
                break

            # Select most frequent pair
            pair = max(stats, key=stats.get)

            # Assign new token ID
            new_id = 256 + i

            # Merge all non-overlapping occurrences
            ids = merge(ids, pair, new_id)

            # Store merge rule
            self.merges[pair] = new_id

            # Construct vocabulary entry
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

            if verbose:
                print(
                    f"Merge {i + 1}/{num_merges}: "
                    f"{pair} -> {new_id} | "
                    f"Frequency: {stats[pair]} | "
                    f"Bytes: {self.vocab[new_id]}"
                )

    def encode(self, text: str) -> list[int]:

        ids = list(text.encode("utf-8"))

        while len(ids) >= 2:
            stats = get_stats(ids)

            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))

            if pair not in self.merges:
                break

            new_id = self.merges[pair]

            ids = merge(ids, pair, new_id)

        return ids

    def decode(self, ids: list[int]) -> str:

        text_bytes = b"".join(self.vocab[token_id] for token_id in ids)

        return text_bytes.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:

        path = Path(path)

        data = {
            "version": 1,
            "type": "byte-level-bpe",
            "vocab_size": len(self.vocab),
            "merges": [
                [a, b, token_id]
                for (a, b), token_id in sorted(
                    self.merges.items(), key=lambda item: item[1]
                )
            ],
        }

        with path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

    def load(self, path: str | Path) -> None:

        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if data["version"] != 1:
            raise ValueError("Unsupported tokenizer version")

        if data["type"] != "byte-level-bpe":
            raise ValueError("Unsupported tokenizer type")

        # Reconstruct the base vocabulary
        merges = {}

        vocab = {i: bytes([i]) for i in range(256)}

        # Reconstruct learned merges and vocabulary
        for a, b, token_id in data["merges"]:
            if token_id != len(vocab):
                raise ValueError("Invalid token ID")

            if a not in vocab or b not in vocab:
                raise ValueError("Invalid merge rule")

            if (a, b) in merges:
                raise ValueError("Duplicate merge rule")

            merges[(a, b)] = token_id

            vocab[token_id] = vocab[a] + vocab[b]

        if len(vocab) != data["vocab_size"]:
            raise ValueError("Vocabulary size mismatch")

        self.merges = merges
        self.vocab = vocab


class RegexBPETokenizer(BPETokenizer):
    def __init__(self, pattern: str = GPT2_PATTERN):

        super().__init__()

        self.pattern = pattern
        self.compiled_pattern = regex.compile(pattern)
        self.special_tokens: dict[str, int] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    def register_special_token(self, token: str) -> int:

        if not token:
            raise ValueError("Special token cannot be empty")

        if token in self.special_tokens:
            return self.special_tokens[token]

        token_id = self.vocab_size

        self.special_tokens[token] = token_id

        return token_id

    def pre_tokenize(self, text: str) -> list[str]:

        return self.compiled_pattern.findall(text)

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:

        if vocab_size < 256:
            raise ValueError("Vocabulary size must be at least 256")

        self.merges = {}

        self.vocab = {i: bytes([i]) for i in range(256)}

        self.special_tokens = {}

        # Split text into chunks
        chunks = self.pre_tokenize(text)

        # Convert each chunk to bytes
        all_ids = [list(chunk.encode("utf-8")) for chunk in chunks]

        num_merges = vocab_size - 256

        for i in range(num_merges):
            stats = {}

            # Accumulate frequencies across all chunks
            for ids in all_ids:
                get_stats(ids, stats)

            if not stats:
                break

            # Select the globally most frequent pair
            pair = max(stats, key=stats.get)

            new_id = 256 + i

            # Merge independently within each chunk
            all_ids = [merge(ids, pair, new_id) for ids in all_ids]

            self.merges[pair] = new_id

            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

            if verbose:
                print(
                    f"Merge {i + 1}/{num_merges}: "
                    f"{pair} -> {new_id} | "
                    f"Frequency: {stats[pair]} | "
                    f"Bytes: {self.vocab[new_id]}"
                )

    def _encode_chunk(self, chunk: str) -> list[int]:

        return super().encode(chunk)

    def encode(self, text: str, allowed_special: bool = False) -> list[int]:

        if allowed_special and self.special_tokens:
            pattern = (
                "("
                + "|".join(
                    regex.escape(token)
                    for token in sorted(self.special_tokens, key=len, reverse=True)
                )
                + ")"
            )

            parts = regex.split(pattern, text)

        else:
            parts = [text]

        ids = []

        for part in parts:
            if allowed_special and part in self.special_tokens:
                ids.append(self.special_tokens[part])

            else:
                for chunk in self.pre_tokenize(part):
                    ids.extend(self._encode_chunk(chunk))

        return ids

    def decode(self, ids: list[int]) -> str:

        inverse_special = {
            token_id: token for token, token_id in self.special_tokens.items()
        }

        parts = []

        for token_id in ids:
            if token_id in self.vocab:
                parts.append(self.vocab[token_id])

            elif token_id in inverse_special:
                parts.append(inverse_special[token_id].encode("utf-8"))

            else:
                raise ValueError(f"Unknown token ID: {token_id}")

        return b"".join(parts).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:

        data = {
            "version": 1,
            "type": "regex-byte-level-bpe",
            "pattern": self.pattern,
            "special_tokens": self.special_tokens,
            "vocab_size": len(self.vocab),
            "merges": [
                [a, b, token_id]
                for (a, b), token_id in sorted(
                    self.merges.items(), key=lambda item: item[1]
                )
            ],
        }

        with Path(path).open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

    def load(self, path: str | Path) -> None:

        with Path(path).open("r", encoding="utf-8") as file:
            data = json.load(file)

        if data["version"] != 1:
            raise ValueError("Unsupported tokenizer version")

        if data["type"] != "regex-byte-level-bpe":
            raise ValueError("Unsupported tokenizer type")

        pattern = data["pattern"]
        compiled_pattern = regex.compile(pattern)

        merges = {}

        vocab = {i: bytes([i]) for i in range(256)}

        for a, b, token_id in data["merges"]:
            if token_id != len(vocab):
                raise ValueError("Invalid token ID")

            if a not in vocab or b not in vocab:
                raise ValueError("Invalid merge rule")

            if (a, b) in merges:
                raise ValueError("Duplicate merge rule")

            merges[(a, b)] = token_id

            vocab[token_id] = vocab[a] + vocab[b]

        if len(vocab) != data["vocab_size"]:
            raise ValueError("Vocabulary size mismatch")

        special_tokens = data.get("special_tokens", {})

        if not isinstance(special_tokens, dict) or any(
            not isinstance(token, str) or not token or type(token_id) is not int
            for token, token_id in special_tokens.items()
        ):
            raise ValueError("Invalid special tokens")

        expected_ids = set(range(len(vocab), len(vocab) + len(special_tokens)))

        if set(special_tokens.values()) != expected_ids:
            raise ValueError("Invalid special token IDs")

        self.special_tokens = special_tokens
        self.pattern = pattern
        self.compiled_pattern = compiled_pattern
        self.merges = merges
        self.vocab = vocab


if __name__ == "__main__":
    tokenizer = RegexBPETokenizer()

    text = "I'm studying AI in 2026!"

    print("Pre-tokenisation:")
    print(tokenizer.pre_tokenize(text))

    corpus = (
        """
    Artificial intelligence is transforming technology.
    Machine learning is a part of artificial intelligence.
    Deep learning is a part of machine learning.
    Language models learn representations of language.
    """
        * 10
    )

    tokenizer.train(corpus, vocab_size=300)

    eot_id = tokenizer.register_special_token("<|endoftext|>")

    test_texts = [
        "Hello World!<|endoftext|>",
        "Machine learning is fascinating.",
        "I'm studying AI in 2026!",
        "Hello World!",
        "नमस्ते दुनिया",
        "こんにちは世界",
        "Hello 😀",
        "Multiple   spaces",
        "Line one\nLine two",
        "",
    ]

    for text in test_texts:
        ids = tokenizer.encode(text, allowed_special=True)
        decoded = tokenizer.decode(ids)

        print("\nOriginal:", repr(text))
        print("Chunks:", tokenizer.pre_tokenize(text))
        print("Encoded:", ids)
        print("Decoded:", repr(decoded))
        print("Round trip:", decoded == text)

        assert decoded == text

    assert tokenizer.encode("<|endoftext|>", allowed_special=True) == [eot_id]

    assert eot_id not in tokenizer.encode("<|endoftext|>")

    # Serialisation verification
    tokenizer.save("regex_tokenizer.json")

    restored = RegexBPETokenizer()
    restored.load("regex_tokenizer.json")

    assert restored.merges == tokenizer.merges
    assert restored.vocab == tokenizer.vocab
    assert restored.pattern == tokenizer.pattern
    assert restored.special_tokens == tokenizer.special_tokens
    assert restored.vocab_size == tokenizer.vocab_size

    for text in test_texts:
        assert restored.encode(text, allowed_special=True) == tokenizer.encode(
            text, allowed_special=True
        )

    print("\nAll verification checks passed.")
