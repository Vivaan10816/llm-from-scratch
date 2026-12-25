from dataclasses import dataclass


@dataclass
class TrainingConfig:
    batch_size: int = 16
    gradient_accumulation_steps: int = 4

    max_steps: int = 1000

    max_lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 100

    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8

    grad_clip: float = 1.0

    eval_interval: int = 100
    eval_batches: int = 20

    log_interval: int = 10
    checkpoint_interval: int = 250

    num_workers: int = 0

    device: str = "auto"
    precision: str = "fp16"

    seed: int = 42

    checkpoint_dir: str = "checkpoints"
    log_dir: str = "artifacts/training"

    def __post_init__(self):
        if self.batch_size <= 0:
            raise ValueError("Batch size must be positive")

        if self.gradient_accumulation_steps <= 0:
            raise ValueError("Gradient accumulation steps must be positive")

        if self.max_steps <= 0:
            raise ValueError("Maximum steps must be positive")

        if not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError("Invalid warmup steps")

        if self.max_lr <= 0:
            raise ValueError("Maximum learning rate must be positive")

        if not 0 <= self.min_lr <= self.max_lr:
            raise ValueError("Invalid minimum learning rate")

        if self.weight_decay < 0:
            raise ValueError("Weight decay cannot be negative")

        if len(self.betas) != 2 or not all(0 <= beta < 1 for beta in self.betas):
            raise ValueError("Invalid optimizer betas")

        if self.eps <= 0:
            raise ValueError("Epsilon must be positive")

        if self.grad_clip <= 0:
            raise ValueError("Gradient clipping must be positive")

        if self.eval_interval <= 0:
            raise ValueError("Evaluation interval must be positive")

        if self.eval_batches <= 0:
            raise ValueError("Evaluation batches must be positive")

        if self.log_interval <= 0:
            raise ValueError("Logging interval must be positive")

        if self.checkpoint_interval <= 0:
            raise ValueError("Checkpoint interval must be positive")

        if self.num_workers < 0:
            raise ValueError("Number of workers cannot be negative")

        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Unsupported device")

        if self.precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError("Unsupported precision")

        if self.seed < 0:
            raise ValueError("Seed cannot be negative")

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps

    def tokens_per_step(self, context_length: int) -> int:
        if context_length <= 0:
            raise ValueError("Context length must be positive")

        return self.effective_batch_size * context_length

    def total_training_tokens(self, context_length: int) -> int:
        return self.tokens_per_step(context_length) * self.max_steps
