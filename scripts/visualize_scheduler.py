from pathlib import Path

import matplotlib.pyplot as plt

from src.scheduler import WarmupCosineScheduler

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "artifacts" / "plots"

MAX_LR = 3e-4
MIN_LR = 3e-5
WARMUP_STEPS = 100
TOTAL_STEPS = 2000


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scheduler = WarmupCosineScheduler(
        max_lr=MAX_LR,
        min_lr=MIN_LR,
        warmup_steps=WARMUP_STEPS,
        total_steps=TOTAL_STEPS,
    )

    steps = list(range(TOTAL_STEPS + 1))

    learning_rates = [scheduler.get_lr(step) for step in steps]

    plt.figure(figsize=(10, 6))

    plt.plot(
        steps,
        learning_rates,
        label="Warmup + Cosine Decay",
        linewidth=2,
    )

    plt.axvline(
        WARMUP_STEPS,
        linestyle="--",
        label="Warmup End",
    )

    plt.axhline(
        MAX_LR,
        linestyle=":",
        label="Maximum Learning Rate",
    )

    plt.axhline(
        MIN_LR,
        linestyle=":",
        label="Minimum Learning Rate",
    )

    plt.xlabel("Optimisation Step")
    plt.ylabel("Learning Rate")
    plt.title("Linear Warmup and Cosine Learning Rate Decay")

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    output_path = OUTPUT_DIR / "learning_rate_schedule.png"

    plt.savefig(output_path, dpi=300)
    plt.close()

    for step in [0, 50, 100, 500, 1000, 1500, 2000]:
        print(f"Step: {step:5d} | LR: {scheduler.get_lr(step):.8f}")

    print(f"\nPlot saved to: {output_path}")


if __name__ == "__main__":
    main()
