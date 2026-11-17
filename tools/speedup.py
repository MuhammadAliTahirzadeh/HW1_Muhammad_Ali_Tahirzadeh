"""Benchmark cached and full-context greedy generation for the M checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import torch

from generate import generate
from model import GPT, GPTConfig
from train import choose_device, load_token_splits


CSV_COLUMNS = [
    "device_name",
    "uncached_median_seconds",
    "uncached_tokens_per_sec",
    "cached_median_seconds",
    "cached_tokens_per_sec",
    "speedup_ratio",
]


def measure_mode(model: GPT, prompt: list[int], use_cache: bool) -> float:
    generate(model, prompt, max_new_tokens=120, temperature=0.0, use_cache=use_cache)
    device = next(model.parameters()).device
    durations = []
    for _ in range(5):
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        generate(model, prompt, max_new_tokens=120, temperature=0.0, use_cache=use_cache)
        if device.type == "cuda":
            torch.cuda.synchronize()
        durations.append(time.perf_counter() - started)
    return statistics.median(durations)


def run(root: Path) -> dict[str, object]:
    with (root / "configs" / "M.json").open("r", encoding="utf-8") as handle:
        settings = json.load(handle)
    train_ids, _, tokenizer = load_token_splits(root, root / "data")
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=int(settings["block_size"]),
        n_layer=int(settings["n_layer"]),
        n_head=int(settings["n_head"]),
        n_embd=int(settings["n_embd"]),
        dropout=float(settings["dropout"]),
    )
    device = choose_device()
    model = GPT(config).to(device)
    checkpoint = torch.load(root / "ckpt" / "M.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint)
    prompt = [int(token) for token in train_ids[:8]]
    if len(prompt) != 8 or len(prompt) + 120 > config.block_size:
        raise ValueError("the speed benchmark needs an eight-token prompt and 120-token capacity")

    uncached_seconds = measure_mode(model, prompt, use_cache=False)
    cached_seconds = measure_mode(model, prompt, use_cache=True)
    row = {
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "uncached_median_seconds": uncached_seconds,
        "uncached_tokens_per_sec": 120.0 / uncached_seconds,
        "cached_median_seconds": cached_seconds,
        "cached_tokens_per_sec": 120.0 / cached_seconds,
        "speedup_ratio": uncached_seconds / cached_seconds,
    }
    output = root / "logs" / "speedup_M.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
    print(json.dumps(row, ensure_ascii=False))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure generation speed for checkpoint M.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    arguments = parser.parse_args()
    run(arguments.root.resolve())


if __name__ == "__main__":
    main()
