"""Add-one smoothed count baseline over the assignment's token ids."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from train import RUN_COLUMNS, _append_csv_row, load_token_splits


def fit_counts(train_ids: np.ndarray, vocab_size: int) -> np.ndarray:
    if train_ids.size < 2:
        raise ValueError("training split needs at least two token ids")
    pair_keys = train_ids[:-1] * vocab_size + train_ids[1:]
    return np.bincount(pair_keys, minlength=vocab_size * vocab_size).reshape(vocab_size, vocab_size)


def validation_loss(train_ids: np.ndarray, val_ids: np.ndarray, vocab_size: int) -> float:
    """Compute mean validation negative log probability in nats per token."""
    if val_ids.size == 0:
        raise ValueError("validation split is empty")
    counts = fit_counts(train_ids, vocab_size)
    contexts = np.concatenate((train_ids[-1:], val_ids[:-1])).astype(np.int64, copy=False)
    targets = val_ids.astype(np.int64, copy=False)
    row_totals = counts.sum(axis=1)
    probabilities = (counts[contexts, targets] + 1.0) / (row_totals[contexts] + vocab_size)
    return float(-np.log(probabilities).mean())


def run(root: Path) -> float:
    started = time.perf_counter()
    train_ids, val_ids, tokenizer = load_token_splits(root, root / "data")
    vocab_size = tokenizer.vocab_size
    loss = validation_loss(train_ids, val_ids, vocab_size)
    row = {
        "run_id": "bigram",
        "params": vocab_size * vocab_size,
        "best_val_loss": loss,
    }
    _append_csv_row(root / "runs.csv", RUN_COLUMNS, row, key="run_id")
    elapsed = time.perf_counter() - started
    print(f"validation_loss_nats_per_token={loss:.8f}")
    print(f"tokens={val_ids.size} wall_time_seconds={elapsed:.3f}")
    return loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and evaluate the add-one bigram baseline.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    arguments = parser.parse_args()
    run(arguments.root.resolve())


if __name__ == "__main__":
    main()
