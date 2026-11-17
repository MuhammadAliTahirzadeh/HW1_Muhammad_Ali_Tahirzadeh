import pytest
import torch

from generate import filter_logits, generate
from model import GPT, GPTConfig


def small_model() -> GPT:
    torch.manual_seed(91)
    return GPT(GPTConfig(vocab_size=32, block_size=12, n_layer=2, n_head=2, n_embd=16, dropout=0.0))


def test_greedy_cached_and_full_recomputation_match() -> None:
    model = small_model()
    prompt = [1, 7, 3, 12]
    cached = generate(model, prompt, max_new_tokens=6, temperature=0.0, use_cache=True)
    uncached = generate(model, prompt, max_new_tokens=6, temperature=0.0, use_cache=False)
    assert cached == uncached
    assert cached[: len(prompt)] == prompt
    assert len(cached) == len(prompt) + 6


def test_top_k_keeps_the_k_highest_logits() -> None:
    logits = torch.tensor([4.0, 3.0, 2.0, 1.0])
    filtered = filter_logits(logits, top_k=2)
    assert torch.isfinite(filtered).tolist() == [True, True, False, False]


def test_top_p_keeps_the_smallest_cumulative_probability_set() -> None:
    probabilities = torch.tensor([0.5, 0.3, 0.2])
    filtered = filter_logits(probabilities.log(), top_p=0.7)
    assert torch.isfinite(filtered).tolist() == [True, True, False]


def test_top_p_runs_after_top_k_renormalization() -> None:
    probabilities = torch.tensor([0.55, 0.30, 0.15])
    filtered = filter_logits(probabilities.log(), top_k=2, top_p=0.6)
    assert torch.isfinite(filtered).tolist() == [True, False, False]


@pytest.mark.parametrize("initial_training", [True, False])
def test_generation_restores_the_previous_model_mode(initial_training: bool) -> None:
    model = small_model()
    model.train(initial_training)
    generate(model, [1, 2], max_new_tokens=2, temperature=0.0)
    assert model.training is initial_training


def test_seeded_sampling_is_repeatable() -> None:
    model = small_model()
    first = generate(model, [1, 2, 3], max_new_tokens=5, seed=314)
    second = generate(model, [1, 2, 3], max_new_tokens=5, seed=314)
    assert first == second


def test_generation_rejects_invalid_prompts_and_limits() -> None:
    model = small_model()
    with pytest.raises(ValueError, match="empty"):
        generate(model, [], max_new_tokens=1)
    with pytest.raises(ValueError, match="exceed"):
        generate(model, [1, 2, 3, 4], max_new_tokens=9)
    with pytest.raises(ValueError, match="nonnegative"):
        generate(model, [1], max_new_tokens=-1)
    with pytest.raises(ValueError, match="temperature"):
        generate(model, [1], max_new_tokens=1, temperature=-0.1)


def test_filtering_rejects_invalid_limits() -> None:
    logits = torch.tensor([1.0, 0.0])
    with pytest.raises(ValueError, match="top_k"):
        filter_logits(logits, top_k=0)
    with pytest.raises(ValueError, match="top_p"):
        filter_logits(logits, top_p=0.0)
