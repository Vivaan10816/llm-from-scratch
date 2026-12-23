import csv
import statistics
import time
from pathlib import Path

from corpus import EVALUATION_CORPORA, TRAIN_CORPUS

from src.tokenizer import BPETokenizer, RegexBPETokenizer

VOCAB_SIZES = [256, 300, 512, 768, 1024]

TOKENIZERS = {
    "basic_bpe": BPETokenizer,
    "regex_bpe": RegexBPETokenizer,
}

NUM_REPEATS = 5

RESULTS_DIR = Path(__file__).resolve().parent / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def measure_training(tokenizer_class, vocab_size):

    tokenizer = tokenizer_class()

    start = time.perf_counter()

    tokenizer.train(
        TRAIN_CORPUS,
        vocab_size=vocab_size,
        verbose=False,
    )

    training_time = time.perf_counter() - start

    learned_token_lengths = [
        len(token_bytes)
        for token_id, token_bytes in tokenizer.vocab.items()
        if token_id >= 256
    ]

    metrics = {
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": len(tokenizer.vocab),
        "num_merges": len(tokenizer.merges),
        "training_time_s": training_time,
        "avg_learned_token_bytes": (
            statistics.mean(learned_token_lengths) if learned_token_lengths else 0
        ),
        "max_learned_token_bytes": (
            max(learned_token_lengths) if learned_token_lengths else 0
        ),
    }

    return tokenizer, metrics


def measure_encoding(tokenizer, text):

    num_bytes = len(text.encode("utf-8"))
    num_characters = len(text)

    ids = tokenizer.encode(text)

    assert tokenizer.decode(ids) == text

    encoding_times = []

    for _ in range(NUM_REPEATS):
        start = time.perf_counter()

        tokenizer.encode(text)

        elapsed = time.perf_counter() - start

        encoding_times.append(elapsed)

    encoding_time = statistics.median(encoding_times)

    num_tokens = len(ids)
    unique_tokens = len(set(ids))

    compression_ratio = num_bytes / num_tokens if num_tokens else 0

    token_reduction = (1 - num_tokens / num_bytes) * 100 if num_bytes else 0

    characters_per_token = num_characters / num_tokens if num_tokens else 0

    vocabulary_utilisation = unique_tokens / len(tokenizer.vocab) * 100

    throughput = num_bytes / encoding_time if encoding_time > 0 else 0

    return {
        "num_bytes": num_bytes,
        "num_characters": num_characters,
        "num_tokens": num_tokens,
        "unique_tokens": unique_tokens,
        "compression_ratio": compression_ratio,
        "token_reduction_pct": token_reduction,
        "characters_per_token": characters_per_token,
        "vocab_utilisation_pct": vocabulary_utilisation,
        "encoding_time_ms": encoding_time * 1000,
        "encoding_throughput_bytes_s": throughput,
    }


def save_results(rows, filename):

    path = RESULTS_DIR / filename

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to: {path}")


def run_experiment():

    training_results = []
    evaluation_results = []

    for tokenizer_name, tokenizer_class in TOKENIZERS.items():
        for vocab_size in VOCAB_SIZES:
            print("\n" + "=" * 70)

            print(f"Tokenizer: {tokenizer_name} | Requested vocabulary: {vocab_size}")

            tokenizer, training_metrics = measure_training(
                tokenizer_class,
                vocab_size,
            )

            training_results.append(
                {
                    "tokenizer": tokenizer_name,
                    **training_metrics,
                }
            )

            print(f"Actual vocabulary: {len(tokenizer.vocab)}")

            print(f"Training time: {training_metrics['training_time_s']:.6f} s")

            for dataset_name, text in EVALUATION_CORPORA.items():
                metrics = measure_encoding(
                    tokenizer,
                    text,
                )

                evaluation_results.append(
                    {
                        "tokenizer": tokenizer_name,
                        "requested_vocab_size": vocab_size,
                        "actual_vocab_size": len(tokenizer.vocab),
                        "dataset": dataset_name,
                        **metrics,
                    }
                )

                print(
                    f"{dataset_name:15s} | "
                    f"Tokens: {metrics['num_tokens']:5d} | "
                    f"CR: {metrics['compression_ratio']:.4f} | "
                    f"CPT: {metrics['characters_per_token']:.4f} | "
                    f"Time: {metrics['encoding_time_ms']:.4f} ms"
                )

    save_results(
        training_results,
        "training_metrics.csv",
    )

    save_results(
        evaluation_results,
        "tokenizer_metrics.csv",
    )

    print("\nExperiment completed successfully.")

    print(f"Training configurations: {len(training_results)}")

    print(f"Evaluation configurations: {len(evaluation_results)}")


if __name__ == "__main__":
    run_experiment()
