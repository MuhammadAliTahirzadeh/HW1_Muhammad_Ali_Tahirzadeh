import math
from pathlib import Path

import pytest
import torch

from model import GPT, GPTConfig


def test_shapes_loss_and_context_limit() -> None:
    model = GPT(GPTConfig(vocab_size=32, block_size=12, n_layer=2, n_head=2, n_embd=16, dropout=0.0))
    idx = torch.randint(0, 32, (3, 7))
    logits, loss = model(idx, idx)
    assert logits.shape == (3, 7, 32)
    assert loss is not None and loss.ndim == 0
    assert model(idx)[1] is None
    with pytest.raises(ValueError, match="block_size"):
        model(torch.zeros((1, 13), dtype=torch.long))


def test_plain_forward_keeps_the_two_item_return() -> None:
    model = GPT(GPTConfig(vocab_size=32, block_size=8, n_layer=1, n_head=2, n_embd=16))
    result = model(torch.randint(0, 32, (1, 4)))
    assert isinstance(result, tuple)
    assert len(result) == 2


@pytest.mark.parametrize("use_pos_emb,post_ln", [(True, False), (False, False), (True, True)])
def test_cached_step_uses_matching_position_and_attention(
    use_pos_emb: bool, post_ln: bool
) -> None:
    torch.manual_seed(37)
    config = GPTConfig(
        vocab_size=32,
        block_size=8,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
        use_pos_emb=use_pos_emb,
        post_ln=post_ln,
    )
    model = GPT(config).eval()
    ids = torch.tensor([[2, 4, 6, 8, 10]])
    with torch.no_grad():
        full_logits, _ = model(ids)
        _, _, cache = model(ids[:, :3], use_cache=True)
        next_logits, _, _ = model(ids[:, 3:4], past_key_values=cache, use_cache=True)
    torch.testing.assert_close(next_logits, full_logits[:, 3:4], rtol=1e-5, atol=1e-6)


def test_causality() -> None:
    torch.manual_seed(12)
    model = GPT(GPTConfig(vocab_size=40, block_size=10, n_layer=2, n_head=2, n_embd=16, dropout=0.0))
    model.eval()
    original = torch.tensor([[1, 2, 3, 4, 5, 6]])
    changed = original.clone()
    changed[0, 4] = 31
    with torch.no_grad():
        before, _ = model(original)
        after, _ = model(changed)
    torch.testing.assert_close(before[:, :4], after[:, :4], rtol=0.0, atol=0.0)


def test_initial_loss_is_near_uniform_cross_entropy() -> None:
    torch.manual_seed(42)
    model = GPT()
    idx = torch.randint(0, 1024, (2, 16))
    targets = (idx + 512) % 1024
    _, loss = model(idx, targets)
    assert loss is not None
    assert abs(float(loss.detach()) - math.log(1024)) < 0.04


def test_output_weight_is_tied_to_token_embedding() -> None:
    model = GPT(GPTConfig(vocab_size=32, block_size=8, n_layer=1, n_head=2, n_embd=16))
    assert model.lm_head.weight is model.token_embedding.weight


def parameter_formula(config: GPTConfig) -> int:
    position_count = config.block_size * config.n_embd if config.use_pos_emb else 0
    return (
        config.vocab_size * config.n_embd
        + position_count
        + config.n_layer * (12 * config.n_embd**2 + 4 * config.n_embd)
        + 2 * config.n_embd
    )


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (GPTConfig(n_layer=2, n_head=2, n_embd=64), 172672),
        (GPTConfig(), 936192),
        (GPTConfig(n_layer=6, n_head=6, n_embd=192), 2880384),
        (GPTConfig(use_pos_emb=False), 919808),
    ],
)
def test_parameter_count_matches_formula(config: GPTConfig, expected: int) -> None:
    model = GPT(config)
    assert model.num_params() == parameter_formula(config) == expected


def test_post_ln_keeps_reference_parameter_count() -> None:
    model = GPT(GPTConfig(post_ln=True))
    assert model.num_params() == 936192
    logits, _ = model(torch.randint(0, 1024, (2, 5)))
    assert logits.shape == (2, 5, 1024)


def test_forbidden_source_spellings_are_absent() -> None:
    root = Path(__file__).resolve().parents[2]
    forbidden = [
        "nn.Multihead" + "Attention",
        "nn." + "Trans" + "former",
        "scaled_dot_product_" + "attention",
        "trans" + "formers",
        "tik" + "token",
        "token" + "izers",
        "sentence" + "piece",
        "min" + "bpe",
        "Trans" + "former",
    ]
    violations = []
    for path in root.rglob("*.py"):
        if ".venv" in path.parts or ".git" in path.parts or "__pycache__" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        for spelling in forbidden:
            if spelling in source:
                violations.append(f"{path.relative_to(root)}: {spelling}")
    assert not violations, "Forbidden source text found: " + "; ".join(violations)
