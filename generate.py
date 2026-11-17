"""Autoregressive sampling with optional per-layer key/value reuse."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn import functional as F

from model import GPT


def filter_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Apply top-k, then nucleus filtering to one vocabulary-logit vector."""
    if logits.ndim != 1:
        raise ValueError("logits must be a one-dimensional vocabulary vector")
    if temperature <= 0:
        raise ValueError("temperature must be positive for logit filtering")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")

    filtered = logits / temperature
    vocab_size = filtered.numel()
    if top_k is not None and top_k < vocab_size:
        keep_ids = torch.topk(filtered, k=top_k).indices
        keep = torch.zeros_like(filtered, dtype=torch.bool).scatter_(0, keep_ids, True)
        filtered = filtered.masked_fill(~keep, float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_probs, sorted_ids = F.softmax(filtered, dim=-1).sort(descending=True)
        remove_sorted = sorted_probs.cumsum(dim=-1) >= top_p
        remove_sorted[1:] = remove_sorted[:-1].clone()
        remove_sorted[0] = False
        remove = torch.zeros_like(remove_sorted).scatter_(0, sorted_ids, remove_sorted)
        filtered = filtered.masked_fill(remove, float("-inf"))
    return filtered


def _sample_next(
    logits: torch.Tensor,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    generator: torch.Generator | None,
) -> int:
    if temperature == 0:
        return int(torch.argmax(logits).item())
    filtered = filter_logits(logits, temperature, top_k, top_p)
    probabilities = F.softmax(filtered, dim=-1)
    token = torch.multinomial(probabilities, num_samples=1, generator=generator)
    return int(token.item())


def _normalize_prompt(prompt_ids: Sequence[int] | torch.Tensor) -> list[int]:
    if isinstance(prompt_ids, torch.Tensor):
        return [int(token) for token in prompt_ids.detach().reshape(-1).tolist()]
    return [int(token) for token in prompt_ids]


def generate(
    model: GPT,
    prompt_ids: Sequence[int] | torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    use_cache: bool = True,
    seed: int | None = None,
) -> list[int]:
    """Return the prompt followed by sampled token ids."""
    result = _normalize_prompt(prompt_ids)
    if not result:
        raise ValueError("prompt_ids must not be empty")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if len(result) + max_new_tokens > model.config.block_size:
        raise ValueError("prompt and new tokens exceed block_size")
    if temperature < 0:
        raise ValueError("temperature must be nonnegative")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")

    parameter = next(model.parameters())
    device = parameter.device
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    previous_mode = model.training
    model.eval()
    past_key_values = None
    try:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                if use_cache and past_key_values is not None:
                    current = torch.tensor([[result[-1]]], dtype=torch.long, device=device)
                    logits, _, past_key_values = model(
                        current, past_key_values=past_key_values, use_cache=True
                    )
                else:
                    current = torch.tensor([result], dtype=torch.long, device=device)
                    if use_cache:
                        logits, _, past_key_values = model(current, use_cache=True)
                    else:
                        logits, _ = model(current)

                token = _sample_next(
                    logits[0, -1], temperature, top_k, top_p, generator
                )
                result.append(token)
    finally:
        model.train(previous_mode)
    return result
