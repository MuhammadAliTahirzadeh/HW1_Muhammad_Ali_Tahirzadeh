"""Byte-level BPE tokenizer with deterministic pair selection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class BPETokenizer:
    """Learn merges over UTF-8 bytes without splitting the input into pieces."""

    def __init__(self, vocab_size: int = 1024) -> None:
        if vocab_size < 256:
            raise ValueError("vocab_size must include the 256 byte values")
        self.vocab_size = int(vocab_size)
        self.merges: list[tuple[int, int]] = []

    @staticmethod
    def _apply_pair(ids: np.ndarray, a: int, b: int, new_id: int) -> np.ndarray:
        """Replace non-overlapping matches from left to right."""
        if ids.size < 2:
            return ids
        matches = np.flatnonzero((ids[:-1] == a) & (ids[1:] == b))
        if matches.size == 0:
            return ids

        if a == b:
            chosen_list: list[int] = []
            next_available = 0
            for position in matches:
                pos = int(position)
                if pos >= next_available:
                    chosen_list.append(pos)
                    next_available = pos + 2
            chosen = np.asarray(chosen_list, dtype=np.int64)
        else:
            chosen = matches.astype(np.int64, copy=False)

        keep = np.ones(ids.size, dtype=np.bool_)
        ids[chosen] = new_id
        keep[chosen + 1] = False
        return ids[keep]

    def train(self, text: str, vocab_size: int | None = None) -> None:
        """Learn the most frequent adjacent-byte pair at each step."""
        target_size = self.vocab_size if vocab_size is None else int(vocab_size)
        if target_size < 256:
            raise ValueError("vocab_size must be at least 256")
        self.vocab_size = target_size
        self.merges = []
        ids = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int32)
        pair_space = target_size * target_size

        for _ in range(target_size - 256):
            if ids.size < 2:
                break
            pair_keys = ids[:-1].astype(np.int64) * target_size + ids[1:]
            counts = np.bincount(pair_keys, minlength=pair_space)
            best_key = int(np.argmax(counts))
            if counts[best_key] == 0:
                break
            a, b = divmod(best_key, target_size)
            self.merges.append((a, b))
            ids = self._apply_pair(ids, a, b, 256 + len(self.merges) - 1)

    def encode(self, text: str) -> list[int]:
        """Encode text by applying the learned merges in order."""
        ids = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int32)
        for merge_index, (a, b) in enumerate(self.merges):
            ids = self._apply_pair(ids, a, b, 256 + merge_index)
        return ids.tolist()

    def decode(self, ids: list[int] | tuple[int, ...]) -> str:
        """Decode token ids back to their original UTF-8 text."""
        pieces = [bytes([value]) for value in range(256)]
        for a, b in self.merges:
            if a >= len(pieces) or b >= len(pieces):
                raise ValueError("merge refers to a token that has not been defined")
            pieces.append(pieces[a] + pieces[b])
        try:
            data = b"".join(pieces[int(token_id)] for token_id in ids)
        except (IndexError, TypeError) as exc:
            raise ValueError("token id is outside this tokenizer's vocabulary") from exc
        return data.decode("utf-8")

    def save(self, path: str | Path) -> None:
        """Write the vocabulary size and merge sequence as UTF-8 JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocab_size": self.vocab_size,
            "merges": [[a, b] for a, b in self.merges],
        }
        with destination.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        """Load a tokenizer saved by :meth:`save`."""
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        tokenizer = cls(vocab_size=int(payload["vocab_size"]))
        tokenizer.merges = [tuple(map(int, pair)) for pair in payload["merges"]]
        if len(tokenizer.merges) > tokenizer.vocab_size - 256:
            raise ValueError("merge list exceeds the declared vocabulary size")
        return tokenizer
