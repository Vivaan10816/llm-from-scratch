import math
import time
from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader

from src.gpt import GPT
from src.optimizer import configure_optimizer
from src.scheduler import WarmupCosineScheduler
from src.training_config import TrainingConfig


class Trainer:
    def __init__(
        self,
        model: GPT,
        config: TrainingConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ):
        if len(train_loader) == 0:
            raise ValueError("Training DataLoader is empty")

        if len(val_loader) == 0:
            raise ValueError("Validation DataLoader is empty")

        if not train_loader.drop_last:
            raise ValueError("Training DataLoader must drop incomplete batches")

        if train_loader.batch_size != config.batch_size:
            raise ValueError("Training batch size does not match configuration")

        self.config = config
        self.device = self._resolve_device(config.device)
        self.precision = self._resolve_precision(config.precision)

        self.model = model.to(self.device)

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.train_iterator = iter(self.train_loader)

        self.optimizer = configure_optimizer(
            model=self.model,
            learning_rate=config.max_lr,
            weight_decay=config.weight_decay,
            betas=config.betas,
            eps=config.eps,
            device_type=self.device.type,
        )

        self.scheduler = WarmupCosineScheduler(
            max_lr=config.max_lr,
            min_lr=config.min_lr,
            warmup_steps=config.warmup_steps,
            total_steps=config.max_steps,
        )

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(self.device.type == "cuda" and self.precision == "fp16"),
        )

        self.global_step = 0
        self.tokens_seen = 0
        self.skipped_steps = 0
        self.skipped_tokens = 0
        self.best_val_loss = float("inf")

        self.history = {
            "train": [],
            "validation": [],
        }

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        return torch.device(device)

    def _resolve_precision(self, precision: str) -> str:
        if self.device.type == "cpu":
            if precision != "fp32":
                print(f"{precision} requested on CPU. Falling back to fp32.")

            return "fp32"

        if precision == "bf16":
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("BF16 is not supported on this GPU")

        return precision

    def _autocast_context(self):
        if self.precision == "fp32":
            return nullcontext()

        dtype = torch.float16 if self.precision == "fp16" else torch.bfloat16

        return torch.autocast(
            device_type=self.device.type,
            dtype=dtype,
        )

    def _get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            x, y = next(self.train_iterator)

        except StopIteration:
            self.train_iterator = iter(self.train_loader)
            x, y = next(self.train_iterator)

        x = x.to(
            self.device,
            non_blocking=self.device.type == "cuda",
        )

        y = y.to(
            self.device,
            non_blocking=self.device.type == "cuda",
        )

        return x, y

    def train_step(self) -> dict:
        self.model.train()

        start = time.perf_counter()

        learning_rate = self.scheduler.step(
            self.optimizer,
            self.global_step + 1,
        )

        accumulation_steps = self.config.gradient_accumulation_steps
        consecutive_skips = 0
        attempted_tokens = 0

        while True:
            self.optimizer.zero_grad(set_to_none=True)

            total_loss = 0.0
            total_tokens = 0

            for _ in range(accumulation_steps):
                x, y = self._get_batch()

                with self._autocast_context():
                    _, loss = self.model(x, y)

                if not torch.isfinite(loss):
                    self.optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError("Non-finite training loss")

                num_tokens = y.numel()

                total_loss += loss.detach().item() * num_tokens
                total_tokens += num_tokens

                scaled_loss = loss / accumulation_steps

                self.scaler.scale(scaled_loss).backward()

            attempted_tokens += total_tokens

            self.scaler.unscale_(self.optimizer)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.config.grad_clip,
                error_if_nonfinite=not self.scaler.is_enabled(),
            )

            previous_scale = self.scaler.get_scale()

            self.scaler.step(self.optimizer)
            self.scaler.update()

            current_scale = self.scaler.get_scale()

            if current_scale < previous_scale:
                self.skipped_steps += 1
                self.skipped_tokens += total_tokens
                consecutive_skips += 1

                print(
                    f"Gradient overflow | "
                    f"Update skipped | "
                    f"Scale: {previous_scale:.1f} "
                    f"-> {current_scale:.1f}",
                    flush=True,
                )

                if consecutive_skips >= 10:
                    raise RuntimeError("Too many consecutive gradient overflows")

                continue

            if not torch.isfinite(grad_norm):
                raise RuntimeError("Non-finite gradient norm")

            break

        self.global_step += 1
        self.tokens_seen += total_tokens

        grad_norm_value = grad_norm.item()

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        elapsed = time.perf_counter() - start

        metrics = {
            "step": self.global_step,
            "loss": total_loss / total_tokens,
            "learning_rate": learning_rate,
            "grad_norm": grad_norm_value,
            "tokens_seen": self.tokens_seen,
            "skipped_steps": self.skipped_steps,
            "skipped_tokens": self.skipped_tokens,
            "grad_scale": current_scale,
            "step_time_s": elapsed,
            "tokens_per_second": attempted_tokens / elapsed,
        }

        self.history["train"].append(metrics)

        return metrics

    @torch.no_grad()
    def evaluate(self) -> dict:
        was_training = self.model.training

        self.model.eval()

        total_loss = 0.0
        total_tokens = 0
        num_batches = 0

        try:
            for batch_index, (x, y) in enumerate(self.val_loader):
                if batch_index >= self.config.eval_batches:
                    break

                x = x.to(
                    self.device,
                    non_blocking=self.device.type == "cuda",
                )

                y = y.to(
                    self.device,
                    non_blocking=self.device.type == "cuda",
                )

                with self._autocast_context():
                    _, loss = self.model(x, y)

                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite validation loss")

                num_tokens = y.numel()

                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens
                num_batches += 1

        finally:
            self.model.train(was_training)

        if total_tokens == 0:
            raise RuntimeError("No validation tokens evaluated")

        val_loss = total_loss / total_tokens

        metrics = {
            "step": self.global_step,
            "loss": val_loss,
            "perplexity": (math.exp(val_loss) if val_loss < 709 else float("inf")),
            "num_batches": num_batches,
            "num_tokens": total_tokens,
        }

        self.best_val_loss = min(
            self.best_val_loss,
            val_loss,
        )

        self.history["validation"].append(metrics)

        return metrics

    def _print_train_metrics(self, metrics: dict) -> None:
        print(
            f"Step {metrics['step']:5d}/{self.config.max_steps} | "
            f"Loss: {metrics['loss']:.4f} | "
            f"LR: {metrics['learning_rate']:.6e} | "
            f"Grad norm: {metrics['grad_norm']:.4f} | "
            f"Scale: {metrics['grad_scale']:.1f} | "
            f"Tokens/s: {metrics['tokens_per_second']:.2f} | "
            f"Time: {metrics['step_time_s']:.4f}s",
            flush=True,
        )

    def _print_val_metrics(self, metrics: dict) -> None:
        print(
            f"Validation | "
            f"Step: {metrics['step']:5d} | "
            f"Loss: {metrics['loss']:.4f} | "
            f"Perplexity: {metrics['perplexity']:.4f}",
            flush=True,
        )

    def train(self) -> dict:
        num_parameters = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )

        print(f"Device: {self.device}")
        print(f"Precision: {self.precision}")
        print(f"Gradient scaling: {self.scaler.is_enabled()}")
        print(f"Trainable parameters: {num_parameters:,}")
        print(f"Maximum steps: {self.config.max_steps}")
        print(f"Micro-batch size: {self.config.batch_size}")

        print(f"Gradient accumulation steps: {self.config.gradient_accumulation_steps}")

        print(f"Effective batch size: {self.config.effective_batch_size}")

        training_start = time.perf_counter()

        if self.global_step == 0:
            initial_metrics = self.evaluate()
            self._print_val_metrics(initial_metrics)

        while self.global_step < self.config.max_steps:
            metrics = self.train_step()

            if (
                self.global_step % self.config.log_interval == 0
                or self.global_step == 1
            ):
                self._print_train_metrics(metrics)

            if (
                self.global_step % self.config.eval_interval == 0
                or self.global_step == self.config.max_steps
            ):
                val_metrics = self.evaluate()
                self._print_val_metrics(val_metrics)

        total_time = time.perf_counter() - training_start

        print("\nTraining completed.")
        print(f"Total training time: {total_time:.2f}s")
        print(f"Successful updates: {self.global_step:,}")
        print(f"Skipped updates: {self.skipped_steps:,}")
        print(f"Tokens used in updates: {self.tokens_seen:,}")
        print(f"Skipped tokens: {self.skipped_tokens:,}")

        print(f"Total tokens processed: {self.tokens_seen + self.skipped_tokens:,}")

        print(f"Best validation loss: {self.best_val_loss:.4f}")

        return self.history
