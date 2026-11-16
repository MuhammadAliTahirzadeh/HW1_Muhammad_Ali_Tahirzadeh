"""Training utilities and command line entry point for the decoder-only GPT."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer


LOG_COLUMNS = ["step", "train_loss", "val_loss", "lr", "tokens_seen"]
RUN_COLUMNS = [
    "run_id",
    "n_layer",
    "n_head",
    "n_embd",
    "block_size",
    "max_lr",
    "max_steps",
    "ablation",
    "params",
    "best_val_loss",
    "final_train_loss",
    "tokens_per_sec",
    "wall_time_min",
]


def learning_rate(step: int, max_lr: float, warmup_steps: int, max_steps: int) -> float:
    """Return the specified one-based linear-warmup/cosine learning rate."""
    if max_steps < 1 or not 1 <= step <= max_steps:
        raise ValueError("step must be between 1 and max_steps")
    if warmup_steps < 0 or warmup_steps >= max_steps:
        raise ValueError("warmup_steps must be nonnegative and less than max_steps")
    if step <= warmup_steps:
        return max_lr * step / warmup_steps
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return max_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def make_optimizer(model: GPT, weight_decay: float = 0.1) -> torch.optim.Optimizer:
    """Build AdamW groups with decay only on matrix and higher-rank weights."""
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=1e-3, betas=(0.9, 0.95))


def clip_grad_norm_manual(parameters: Iterable[torch.nn.Parameter], max_norm: float = 1.0) -> torch.Tensor:
    """Clip a global gradient norm without a framework clipping helper."""
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not gradients:
        return torch.tensor(0.0)
    squared_norm = torch.stack([gradient.detach().pow(2).sum() for gradient in gradients]).sum()
    total_norm = torch.sqrt(squared_norm)
    if torch.isfinite(total_norm) and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-12)
        for gradient in gradients:
            gradient.mul_(scale)
    return total_norm


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_token_splits(root: Path, cache_dir: Path) -> tuple[np.ndarray, np.ndarray, BPETokenizer]:
    """Load cached ids or encode the fixed character split once."""
    tokenizer = BPETokenizer.load(root / "tokenizer.json")
    train_cache = cache_dir / "token_ids_train.npy"
    val_cache = cache_dir / "token_ids_val.npy"
    if train_cache.exists() and val_cache.exists():
        return np.load(train_cache), np.load(val_cache), tokenizer

    with (root / "data" / "input.txt").open("r", encoding="utf-8") as handle:
        text = handle.read()
    split_at = int(len(text) * 0.9)
    train_ids = np.asarray(tokenizer.encode(text[:split_at]), dtype=np.int64)
    val_ids = np.asarray(tokenizer.encode(text[split_at:]), dtype=np.int64)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(train_cache, train_ids)
    np.save(val_cache, val_ids)
    return train_ids, val_ids, tokenizer


def _sample_windows(
    ids: torch.Tensor,
    batch_size: int,
    block_size: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if ids.numel() <= block_size:
        raise ValueError("token split must contain more tokens than block_size")
    starts = torch.randint(
        0, ids.numel() - block_size, (batch_size,), generator=generator, device=device
    )
    offsets = torch.arange(block_size, device=device)
    x = ids[starts[:, None] + offsets]
    y = ids[starts[:, None] + offsets + 1]
    return x, y


def evaluate(
    model: GPT,
    val_ids: torch.Tensor,
    batch_size: int,
    block_size: int,
    generator: torch.Generator,
    device: torch.device,
    batches: int = 50,
) -> float:
    previous_mode = model.training
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for _ in range(batches):
            x, y = _sample_windows(val_ids, batch_size, block_size, generator, device)
            _, loss = model(x, y)
            assert loss is not None
            losses.append(float(loss.item()))
    model.train(previous_mode)
    return float(np.mean(losses))


def _model_config(settings: dict[str, object], vocab_size: int) -> GPTConfig:
    ablation = str(settings.get("ablation", "none"))
    return GPTConfig(
        vocab_size=vocab_size,
        block_size=int(settings["block_size"]),
        n_layer=int(settings["n_layer"]),
        n_head=int(settings["n_head"]),
        n_embd=int(settings["n_embd"]),
        dropout=float(settings["dropout"]),
        use_pos_emb=ablation != "no_pos_emb",
        post_ln=ablation == "post_ln",
    )


def _append_csv_row(path: Path, columns: list[str], row: dict[str, object], key: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != columns:
                raise ValueError(f"Unexpected CSV columns in {path}: {reader.fieldnames}")
            rows = [existing for existing in reader if key is None or existing.get(key) != str(row[key])]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow({column: row.get(column, "") for column in columns})


def _write_log_row(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    has_rows = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS, lineterminator="\n")
        if not has_rows:
            writer.writeheader()
        writer.writerow(row)


def _build_run_row(
    settings: dict[str, object],
    model: GPT,
    best_val_loss: float | None,
    final_train_loss: float | None,
    training_seconds: float,
    wall_seconds: float,
    steps_completed: int,
) -> dict[str, object]:
    tokens_seen = steps_completed * int(settings["batch_size"]) * int(settings["block_size"])
    tokens_per_sec = tokens_seen / training_seconds if training_seconds > 0 else ""
    return {
        "run_id": settings["run_id"],
        "n_layer": settings["n_layer"],
        "n_head": settings["n_head"],
        "n_embd": settings["n_embd"],
        "block_size": settings["block_size"],
        "max_lr": settings["max_lr"],
        "max_steps": settings["max_steps"],
        "ablation": settings.get("ablation", ""),
        "params": model.num_params(),
        "best_val_loss": "" if best_val_loss is None else best_val_loss,
        "final_train_loss": "" if final_train_loss is None else final_train_loss,
        "tokens_per_sec": tokens_per_sec,
        "wall_time_min": wall_seconds / 60.0,
    }


def train_run(
    settings: dict[str, object],
    root: Path,
    *,
    smoke: bool = False,
    eval_batches: int = 50,
) -> dict[str, object]:
    """Run one training configuration, with isolated outputs for smoke mode."""
    os.environ["PYTHONUTF8"] = "1"
    torch.set_num_threads(os.cpu_count() or 1)
    seed_everything(int(settings["seed"]))
    cache_dir = root / "scratch" / "smoke_cache" if smoke else root / "data"
    train_np, val_np, tokenizer = load_token_splits(root, cache_dir)
    device = choose_device()
    train_ids = torch.from_numpy(train_np).to(device=device, dtype=torch.long)
    val_ids = torch.from_numpy(val_np).to(device=device, dtype=torch.long)
    config = _model_config(settings, tokenizer.vocab_size)
    model = GPT(config).to(device)
    optimizer = make_optimizer(model)
    train_generator = torch.Generator(device=device).manual_seed(int(settings["seed"]) + 1)
    eval_generator = torch.Generator(device=device).manual_seed(int(settings["seed"]) + 2)

    if smoke:
        output_dir = root / "scratch" / "smoke"
        log_path = output_dir / "smoke.csv"
        checkpoint_path = output_dir / "smoke.pt"
        runs_path = None
    else:
        output_dir = root
        log_path = root / "logs" / f"{settings['run_id']}.csv"
        checkpoint_path = root / "ckpt" / f"{settings['run_id']}.pt"
        runs_path = root / "runs.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path.unlink(missing_ok=True)
    with log_path.open("w", encoding="utf-8", newline="") as handle:
        csv.DictWriter(handle, fieldnames=LOG_COLUMNS, lineterminator="\n").writeheader()

    best_val_loss: float | None = None
    train_window: list[float] = []
    final_train_loss: float | None = None
    training_seconds = 0.0
    wall_start = time.perf_counter()
    steps_completed = 0
    last_lr = float(settings["max_lr"])
    max_steps = int(settings["max_steps"])
    batch_size = int(settings["batch_size"])
    block_size = int(settings["block_size"])
    warmup_steps = int(settings["warmup_steps"])
    eval_interval = int(settings["eval_interval"])
    diverged = False

    for step in range(1, max_steps + 1):
        last_lr = learning_rate(step, float(settings["max_lr"]), warmup_steps, max_steps)
        for group in optimizer.param_groups:
            group["lr"] = last_lr
        step_start = time.perf_counter()
        x, y = _sample_windows(train_ids, batch_size, block_size, train_generator, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        assert loss is not None
        loss_value = float(loss.detach().item())
        steps_completed = step
        if not math.isfinite(loss_value):
            final_train_loss = loss_value
            _write_log_row(
                log_path,
                {
                    "step": step,
                    "train_loss": loss_value,
                    "val_loss": "",
                    "lr": last_lr,
                    "tokens_seen": step * batch_size * block_size,
                },
            )
            diverged = True
            break
        loss.backward()
        clip_grad_norm_manual(model.parameters(), 1.0)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        training_seconds += time.perf_counter() - step_start
        train_window.append(loss_value)
        final_train_loss = loss_value

        if step % eval_interval == 0 or step == max_steps:
            train_loss_mean = float(np.mean(train_window))
            val_loss = evaluate(
                model, val_ids, batch_size, block_size, eval_generator, device, batches=eval_batches
            )
            _write_log_row(
                log_path,
                {
                    "step": step,
                    "train_loss": train_loss_mean,
                    "val_loss": val_loss,
                    "lr": last_lr,
                    "tokens_seen": step * batch_size * block_size,
                },
            )
            final_train_loss = train_loss_mean
            if not math.isfinite(val_loss):
                diverged = True
                train_window.clear()
                break
            if math.isfinite(val_loss) and (best_val_loss is None or val_loss < best_val_loss):
                best_val_loss = val_loss
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), checkpoint_path)
            train_window.clear()

    wall_seconds = time.perf_counter() - wall_start
    row = _build_run_row(
        settings,
        model,
        best_val_loss,
        final_train_loss,
        training_seconds,
        wall_seconds,
        steps_completed,
    )
    if runs_path is not None:
        _append_csv_row(runs_path, RUN_COLUMNS, row, key="run_id")
    return {**row, "diverged": diverged, "device": str(device)}


def benchmark_steps(settings: dict[str, object], root: Path, measured_steps: int = 20) -> float:
    """Measure M-style optimizer steps after a short warm-up, without run outputs."""
    os.environ["PYTHONUTF8"] = "1"
    torch.set_num_threads(os.cpu_count() or 1)
    seed_everything(int(settings["seed"]))
    train_np, _, tokenizer = load_token_splits(root, root / "data")
    device = choose_device()
    train_ids = torch.from_numpy(train_np).to(device=device, dtype=torch.long)
    model = GPT(_model_config(settings, tokenizer.vocab_size)).to(device)
    optimizer = make_optimizer(model)
    generator = torch.Generator(device=device).manual_seed(int(settings["seed"]) + 10)
    total_steps = measured_steps + 5
    start = None
    for step in range(total_steps):
        x, y = _sample_windows(
            train_ids,
            int(settings["batch_size"]),
            int(settings["block_size"]),
            generator,
            device,
        )
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        assert loss is not None
        loss.backward()
        clip_grad_norm_manual(model.parameters(), 1.0)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if step == 4:
            start = time.perf_counter()
    assert start is not None
    elapsed = time.perf_counter() - start
    return measured_steps / elapsed


def _load_config(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        settings = json.load(handle)
    required = {
        "run_id", "n_layer", "n_head", "n_embd", "block_size", "dropout", "batch_size",
        "max_steps", "max_lr", "warmup_steps", "eval_interval", "seed",
    }
    missing = required - settings.keys()
    if missing:
        raise ValueError(f"Config is missing keys: {sorted(missing)}")
    return settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the assignment GPT model.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--benchmark-steps", type=int, default=20)
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parent
    settings = _load_config(arguments.config)
    if arguments.benchmark:
        speed = benchmark_steps(settings, root, measured_steps=arguments.benchmark_steps)
        print(f"steps_per_second={speed:.6f}")
        return
    if arguments.smoke:
        smoke_settings = dict(settings)
        smoke_settings.update(
            run_id="smoke",
            block_size=min(16, int(settings["block_size"])),
            batch_size=2,
            max_steps=4,
            warmup_steps=2,
            eval_interval=2,
        )
        result = train_run(smoke_settings, root, smoke=True, eval_batches=2)
        print(json.dumps(result, ensure_ascii=False))
        return
    result = train_run(settings, root)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
