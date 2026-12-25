import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.checkpoint import (
    CheckpointManager,
    capture_rng_state,
    restore_rng_state,
)
from src.gpt import GPT
from src.optimizer import configure_optimizer
from src.sampler import ResumableBatchSampler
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

        batch_sampler = train_loader.batch_sampler

        if isinstance(batch_sampler, ResumableBatchSampler):
            self.resumable_sampler = batch_sampler

            if train_loader.num_workers != 0:
                raise ValueError("Resumable training requires num_workers=0")

            batch_size = batch_sampler.batch_size
            drop_last = batch_sampler.drop_last

        else:
            self.resumable_sampler = None

            batch_size = train_loader.batch_size
            drop_last = train_loader.drop_last

        if not drop_last:
            raise ValueError("Training DataLoader must drop incomplete batches")

        if batch_size != config.batch_size:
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

        self.checkpoint_manager = CheckpointManager(config.checkpoint_dir)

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

        is_best = val_loss < self.best_val_loss

        if is_best:
            self.best_val_loss = val_loss

        metrics = {
            "step": self.global_step,
            "loss": val_loss,
            "perplexity": (math.exp(val_loss) if val_loss < 709 else float("inf")),
            "num_batches": num_batches,
            "num_tokens": total_tokens,
            "is_best": is_best,
        }

        self.history["validation"].append(metrics)

        return metrics

    def checkpoint_state(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "model_config": asdict(self.model.config),
            "training_config": asdict(self.config),
            "precision": self.precision,
            "global_step": self.global_step,
            "tokens_seen": self.tokens_seen,
            "skipped_steps": self.skipped_steps,
            "skipped_tokens": self.skipped_tokens,
            "best_val_loss": self.best_val_loss,
            "history": self.history,
            "sampler_state": (
                self.resumable_sampler.state_dict()
                if self.resumable_sampler is not None
                else None
            ),
            "rng_state": capture_rng_state(),
        }

    def save_checkpoint(
        self,
        is_best: bool = False,
        save_periodic: bool = True,
    ) -> dict:
        state = self.checkpoint_state()

        paths = self.checkpoint_manager.save(
            state=state,
            step=self.global_step,
            is_best=is_best,
            save_periodic=save_periodic,
        )

        print(
            f"Checkpoint saved | Step: {self.global_step}",
            flush=True,
        )

        if is_best:
            print(
                f"New best model | Validation loss: {self.best_val_loss:.4f}",
                flush=True,
            )

        return paths

    def load_checkpoint(
        self,
        path: str | Path | None = None,
    ) -> None:
        if path is None:
            state = self.checkpoint_manager.load_latest(map_location="cpu")
        else:
            state = self.checkpoint_manager.load(
                path,
                map_location="cpu",
            )

        if state["model_config"] != asdict(self.model.config):
            raise ValueError("Model configuration mismatch")

        saved_config = state["training_config"]
        current_config = asdict(self.config)

        ignored_fields = {
            "checkpoint_dir",
            "log_dir",
            "log_interval",
            "checkpoint_interval",
        }

        for key, value in saved_config.items():
            if key in ignored_fields:
                continue

            if current_config.get(key) != value:
                raise ValueError(f"Training configuration mismatch: {key}")

        if state["precision"] != self.precision:
            raise ValueError("Training precision mismatch")

        sampler_state = state.get("sampler_state")

        if sampler_state is not None and self.resumable_sampler is None:
            raise ValueError("Checkpoint requires a resumable sampler")

        if sampler_state is None and self.resumable_sampler is not None:
            raise ValueError("Checkpoint does not contain sampler state")

        self.model.load_state_dict(
            state["model"],
            strict=True,
        )

        self.optimizer.load_state_dict(state["optimizer"])

        if self.scaler.is_enabled():
            self.scaler.load_state_dict(state["scaler"])

        self.global_step = state["global_step"]
        self.tokens_seen = state["tokens_seen"]
        self.skipped_steps = state["skipped_steps"]
        self.skipped_tokens = state["skipped_tokens"]
        self.best_val_loss = state["best_val_loss"]
        self.history = state["history"]

        self.scheduler.step(
            self.optimizer,
            self.global_step,
        )

        if sampler_state is not None:
            self.resumable_sampler.load_state_dict(sampler_state)

        self.train_iterator = iter(self.train_loader)

        restore_rng_state(state["rng_state"])

        print(
            f"Checkpoint restored | Step: {self.global_step}",
            flush=True,
        )

        print(
            f"Tokens seen: {self.tokens_seen:,} | "
            f"Best validation loss: {self.best_val_loss:.4f}",
            flush=True,
        )

        if self.resumable_sampler is not None:
            print(
                f"Sampler epoch: "
                f"{self.resumable_sampler.epoch} | "
                f"Position: "
                f"{self.resumable_sampler.position}",
                flush=True,
            )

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
        print(f"Starting step: {self.global_step}")
        print(f"Maximum steps: {self.config.max_steps}")
        print(f"Micro-batch size: {self.config.batch_size}")

        print(f"Gradient accumulation steps: {self.config.gradient_accumulation_steps}")

        print(f"Effective batch size: {self.config.effective_batch_size}")

        print(f"Resumable sampling: {self.resumable_sampler is not None}")

        training_start = time.perf_counter()

        if self.global_step == 0 and not self.history["validation"]:
            initial_metrics = self.evaluate()
            self._print_val_metrics(initial_metrics)

            self.save_checkpoint(
                is_best=initial_metrics["is_best"],
                save_periodic=False,
            )

        while self.global_step < self.config.max_steps:
            metrics = self.train_step()

            if (
                self.global_step % self.config.log_interval == 0
                or self.global_step == 1
            ):
                self._print_train_metrics(metrics)

            is_best = False

            if (
                self.global_step % self.config.eval_interval == 0
                or self.global_step == self.config.max_steps
            ):
                val_metrics = self.evaluate()
                self._print_val_metrics(val_metrics)

                is_best = val_metrics["is_best"]

            save_periodic = (
                self.global_step % self.config.checkpoint_interval == 0
                or self.global_step == self.config.max_steps
            )

            if is_best or save_periodic:
                self.save_checkpoint(
                    is_best=is_best,
                    save_periodic=save_periodic,
                )

        total_time = time.perf_counter() - training_start

        print("\nTraining completed.")
        print(f"Training session time: {total_time:.2f}s")
        print(f"Successful updates: {self.global_step:,}")
        print(f"Skipped updates: {self.skipped_steps:,}")
        print(f"Tokens used in updates: {self.tokens_seen:,}")
        print(f"Skipped tokens: {self.skipped_tokens:,}")

        print(f"Total tokens processed: {self.tokens_seen + self.skipped_tokens:,}")

        print(f"Best validation loss: {self.best_val_loss:.4f}")

        return self.history
