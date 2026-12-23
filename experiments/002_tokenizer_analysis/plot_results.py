from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

evaluation = pd.read_csv(RESULTS_DIR / "tokenizer_metrics.csv")

training = pd.read_csv(RESULTS_DIR / "training_metrics.csv")

TOKENIZERS = {
    "basic_bpe": "Basic BPE",
    "regex_bpe": "Regex BPE",
}

plt.rcParams.update(
    {
        "figure.figsize": (10, 6),
        "figure.dpi": 120,
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def plot_compression():

    for tokenizer, label in TOKENIZERS.items():
        for dataset in ["train", "multilingual"]:
            subset = evaluation[
                (evaluation["tokenizer"] == tokenizer)
                & (evaluation["dataset"] == dataset)
            ].sort_values("requested_vocab_size")

            plt.plot(
                subset["requested_vocab_size"],
                subset["compression_ratio"],
                marker="o",
                linestyle="-" if dataset == "train" else "--",
                label=f"{label} — {dataset}",
            )

    plt.xlabel("Requested vocabulary size")
    plt.ylabel("Bytes per token")
    plt.title("Vocabulary Size vs Compression Ratio")
    plt.legend()

    save_plot("01_compression_ratio.png")


def plot_token_reduction():

    for tokenizer, label in TOKENIZERS.items():
        subset = evaluation[
            (evaluation["tokenizer"] == tokenizer)
            & (evaluation["dataset"] == "multilingual")
        ].sort_values("requested_vocab_size")

        plt.plot(
            subset["requested_vocab_size"],
            subset["token_reduction_pct"],
            marker="o",
            label=label,
        )

    plt.xlabel("Requested vocabulary size")
    plt.ylabel("Token reduction (%)")
    plt.title("Token Reduction on Unseen Multilingual Text")
    plt.legend()

    save_plot("02_token_reduction.png")


def plot_multilingual_efficiency():

    subset = evaluation[
        (evaluation["requested_vocab_size"] == 1024)
        & (evaluation["dataset"] != "train")
    ]

    comparison = subset.pivot(
        index="dataset",
        columns="tokenizer",
        values="characters_per_token",
    )

    comparison = comparison.rename(columns=TOKENIZERS)

    comparison.plot(
        kind="bar",
        figsize=(10, 6),
        rot=0,
    )

    plt.xlabel("Evaluation dataset")
    plt.ylabel("Characters per token")
    plt.title("Multilingual Tokenisation Efficiency")
    plt.legend()

    save_plot("03_multilingual_efficiency.png")


def plot_generalisation_gap():

    for tokenizer, label in TOKENIZERS.items():
        subset = evaluation[evaluation["tokenizer"] == tokenizer]

        pivot = subset.pivot(
            index="requested_vocab_size",
            columns="dataset",
            values="compression_ratio",
        )

        gap = pivot["train"] - pivot["multilingual"]

        plt.plot(
            gap.index,
            gap.values,
            marker="o",
            label=label,
        )

    plt.axhline(0, linestyle="--", alpha=0.5)

    plt.xlabel("Requested vocabulary size")
    plt.ylabel("Generalisation gap")
    plt.title("Training vs Held-out Compression Gap")
    plt.legend()

    save_plot("04_generalisation_gap.png")


def plot_training_time():

    for tokenizer, label in TOKENIZERS.items():
        subset = training[training["tokenizer"] == tokenizer].sort_values(
            "requested_vocab_size"
        )

        plt.plot(
            subset["requested_vocab_size"],
            subset["training_time_s"],
            marker="o",
            label=label,
        )

    plt.xlabel("Requested vocabulary size")
    plt.ylabel("Training time (seconds)")
    plt.title("Vocabulary Size vs Tokenizer Training Time")
    plt.legend()

    save_plot("05_training_time.png")


def plot_encoding_throughput():

    for tokenizer, label in TOKENIZERS.items():
        subset = evaluation[
            (evaluation["tokenizer"] == tokenizer)
            & (evaluation["dataset"] == "multilingual")
        ].sort_values("requested_vocab_size")

        plt.plot(
            subset["requested_vocab_size"],
            subset["encoding_throughput_bytes_s"],
            marker="o",
            label=label,
        )

    plt.yscale("log")

    plt.xlabel("Requested vocabulary size")
    plt.ylabel("Encoding throughput (bytes/second)")
    plt.title("Encoding Throughput on Unseen Multilingual Text")
    plt.legend()

    save_plot("06_encoding_throughput.png")


def plot_token_lengths():

    for tokenizer, label in TOKENIZERS.items():
        subset = training[
            (training["tokenizer"] == tokenizer) & (training["num_merges"] > 0)
        ].sort_values("requested_vocab_size")

        plt.plot(
            subset["requested_vocab_size"],
            subset["avg_learned_token_bytes"],
            marker="o",
            label=f"{label} — Average",
        )

        plt.plot(
            subset["requested_vocab_size"],
            subset["max_learned_token_bytes"],
            marker="s",
            linestyle="--",
            label=f"{label} — Maximum",
        )

    plt.xlabel("Requested vocabulary size")
    plt.ylabel("Learned token length (bytes)")
    plt.title("Learned Token Length Analysis")
    plt.legend()

    save_plot("07_token_lengths.png")


def plot_encoding_latency():

    for tokenizer, label in TOKENIZERS.items():
        subset = evaluation[
            (evaluation["tokenizer"] == tokenizer) & (evaluation["dataset"] == "train")
        ].sort_values("requested_vocab_size")

        plt.plot(
            subset["requested_vocab_size"],
            subset["encoding_time_ms"],
            marker="o",
            label=label,
        )

    plt.yscale("log")

    plt.xlabel("Requested vocabulary size")
    plt.ylabel("Encoding latency (milliseconds)")
    plt.title("Encoding Latency on Training Corpus")
    plt.legend()

    save_plot("08_encoding_latency.png")


def plot_vocabulary_utilisation():

    for tokenizer, label in TOKENIZERS.items():
        subset = evaluation[
            (evaluation["tokenizer"] == tokenizer)
            & (evaluation["dataset"] == "multilingual")
        ].sort_values("requested_vocab_size")

        plt.plot(
            subset["requested_vocab_size"],
            subset["vocab_utilisation_pct"],
            marker="o",
            label=label,
        )

    plt.xlabel("Requested vocabulary size")
    plt.ylabel("Vocabulary utilisation (%)")
    plt.title("Vocabulary Utilisation on Unseen Text")
    plt.legend()

    save_plot("09_vocabulary_utilisation.png")


if __name__ == "__main__":
    plot_compression()
    plot_token_reduction()
    plot_multilingual_efficiency()
    plot_generalisation_gap()
    plot_training_time()
    plot_encoding_throughput()
    plot_token_lengths()
    plot_encoding_latency()
    plot_vocabulary_utilisation()

    print(f"All plots saved to: {PLOTS_DIR}")
