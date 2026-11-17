"""A compact decoder-only GPT built from basic PyTorch layers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 1024
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    use_pos_emb: bool = True
    post_ln: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.block_size <= 0:
            raise ValueError("vocab_size and block_size must be positive")
        if self.n_layer <= 0 or self.n_head <= 0 or self.n_embd <= 0:
            raise ValueError("layer, head, and embedding counts must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_size = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        causal = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", causal, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, steps, channels = x.shape
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        q = q.view(batch, steps, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(batch, steps, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(batch, steps, self.n_head, self.head_size).transpose(1, 2)

        past_steps = 0
        if past_key_value is not None:
            past_k, past_v = past_key_value
            past_steps = past_k.size(2)
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        scores = (q @ k.transpose(-2, -1)) * (self.head_size ** -0.5)
        allowed = self.causal_mask[past_steps : past_steps + steps, : k.size(2)]
        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        attended = weights @ v
        attended = attended.transpose(1, 2).contiguous().view(batch, steps, channels)
        output = self.proj(attended)
        if use_cache:
            return output, (k, v)
        return output


class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.up = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.down = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = F.gelu(x, approximate="tanh")
        x = self.down(x)
        return self.dropout(x)


class GPTBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(config.n_embd)
        self.ffn_norm = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ffn = FeedForward(config)
        self.post_ln = config.post_ln

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attention_input = x if self.post_ln else self.attn_norm(x)
        if use_cache:
            attention_output, present = self.attn(attention_input, past_key_value, use_cache=True)
        else:
            attention_output = self.attn(attention_input, past_key_value, use_cache=False)
        x = x + attention_output
        if self.post_ln:
            x = self.attn_norm(x)
            x = self.ffn_norm(x + self.ffn(x))
        else:
            x = x + self.ffn(self.ffn_norm(x))
        if use_cache:
            return x, present
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig | None = None) -> None:
        super().__init__()
        self.config = config or GPTConfig()
        self.token_embedding = nn.Embedding(self.config.vocab_size, self.config.n_embd)
        if self.config.use_pos_emb:
            self.position_embedding = nn.Embedding(self.config.block_size, self.config.n_embd)
        else:
            self.position_embedding = None
        self.embedding_dropout = nn.Dropout(self.config.dropout)
        self.blocks = nn.ModuleList([GPTBlock(self.config) for _ in range(self.config.n_layer)])
        self.final_norm = nn.LayerNorm(self.config.n_embd)
        self.lm_head = nn.Linear(self.config.n_embd, self.config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        past_key_values: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[
        torch.Tensor, torch.Tensor | None, tuple[tuple[torch.Tensor, torch.Tensor], ...]
    ]:
        if idx.ndim != 2:
            raise ValueError("idx must have shape [batch, time]")
        batch, steps = idx.shape
        if past_key_values is not None and not use_cache:
            raise ValueError("past_key_values requires use_cache=True")
        if past_key_values is not None and len(past_key_values) != self.config.n_layer:
            raise ValueError("past_key_values must contain one pair per layer")
        past_steps = 0 if past_key_values is None else past_key_values[0][0].size(2)
        if past_key_values is not None:
            if any(key.size(2) != past_steps or value.size(2) != past_steps for key, value in past_key_values):
                raise ValueError("all cached keys and values must have the same sequence length")
        if past_steps + steps > self.config.block_size:
            raise ValueError("sequence length exceeds block_size")

        x = self.token_embedding(idx)
        if self.position_embedding is not None:
            positions = torch.arange(past_steps, past_steps + steps, device=idx.device)
            x = x + self.position_embedding(positions)[None, :, :]
        x = self.embedding_dropout(x)
        present_key_values: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_index, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[layer_index]
            if use_cache:
                x, present = block(x, past, use_cache=True)
                present_key_values.append(present)
            else:
                x = block(x, past, use_cache=False)
        logits = self.lm_head(self.final_norm(x))

        loss = None
        if targets is not None:
            if targets.shape != (batch, steps):
                raise ValueError("targets must have the same [batch, time] shape as idx")
            loss = F.cross_entropy(logits.reshape(-1, self.config.vocab_size), targets.reshape(-1))
        if use_cache:
            return logits, loss, tuple(present_key_values)
        return logits, loss

    def num_params(self) -> int:
        """Count unique trainable parameter tensors, respecting tied weights."""
        unique = {id(parameter): parameter for parameter in self.parameters()}
        return sum(parameter.numel() for parameter in unique.values())
