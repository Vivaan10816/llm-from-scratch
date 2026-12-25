import math

from torch.optim import Optimizer


class WarmupCosineScheduler:
    def __init__(
        self,
        max_lr: float,
        min_lr: float,
        warmup_steps: int,
        total_steps: int,
    ):
        if max_lr <= 0:
            raise ValueError("Maximum learning rate must be positive")

        if min_lr < 0 or min_lr > max_lr:
            raise ValueError("Invalid minimum learning rate")

        if warmup_steps < 0:
            raise ValueError("Warmup steps cannot be negative")

        if total_steps <= warmup_steps:
            raise ValueError("Total steps must exceed warmup steps")

        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps

    def get_lr(self, step: int) -> float:

        if step < 0:
            raise ValueError("Step cannot be negative")

        if step < self.warmup_steps:
            return self.max_lr * step / self.warmup_steps

        if step >= self.total_steps:
            return self.min_lr

        progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)

        coefficient = 0.5 * (1 + math.cos(math.pi * progress))

        return self.min_lr + coefficient * (self.max_lr - self.min_lr)

    def step(
        self,
        optimizer: Optimizer,
        step: int,
    ) -> float:

        learning_rate = self.get_lr(step)

        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        return learning_rate
