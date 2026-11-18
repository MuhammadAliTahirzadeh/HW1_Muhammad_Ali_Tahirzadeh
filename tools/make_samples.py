"""Generate the three specified samples from the best L checkpoint."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch


def create_samples(root: Path) -> Path:
    from generate import generate
    from model import GPT, GPTConfig
    from tokenizer import BPETokenizer
    from train import choose_device

    with (root / "configs" / "L.json").open("r", encoding="utf-8") as handle:
        settings = json.load(handle)
    tokenizer = BPETokenizer.load(root / "tokenizer.json")
    newline_ids = tokenizer.encode("\n")
    if len(newline_ids) != 1:
        raise ValueError("the required newline prompt must encode as one token")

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
    checkpoint = torch.load(root / "ckpt" / "L.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint)
    model.eval()

    sections = [
        "Run L best-checkpoint samples",
        "Prompt: one newline token; 120 new tokens; temperature 0.8; KV cache enabled.",
        f"Checkpoint: ckpt/L.pt; device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}.",
    ]
    for seed in (1, 2, 3):
        ids = generate(
            model,
            newline_ids,
            max_new_tokens=120,
            temperature=0.8,
            use_cache=True,
            seed=seed,
        )
        if len(ids) != len(newline_ids) + 120:
            raise RuntimeError("generation did not return the requested number of new tokens")
        sections.append(f"\n--- Seed {seed} ---\n{tokenizer.decode(ids)}")

    destination = root / "samples.txt"
    destination.write_text("\n".join(sections) + "\n", encoding="utf-8")
    return destination


def main() -> None:
    torch.set_num_threads(os.cpu_count() or 1)
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    print(create_samples(root))


if __name__ == "__main__":
    main()
