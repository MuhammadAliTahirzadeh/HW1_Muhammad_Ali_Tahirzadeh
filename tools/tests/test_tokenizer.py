import random

from tokenizer import BPETokenizer


def slow_train(text: str, vocab_size: int) -> list[tuple[int, int]]:
    ids = list(text.encode("utf-8"))
    merges: list[tuple[int, int]] = []
    for _ in range(vocab_size - 256):
        counts: dict[tuple[int, int], int] = {}
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        if not counts:
            break
        highest = max(counts.values())
        pair = min(pair for pair, count in counts.items() if count == highest)
        merges.append(pair)
        next_ids: list[int] = []
        position = 0
        while position < len(ids):
            if position + 1 < len(ids) and (ids[position], ids[position + 1]) == pair:
                next_ids.append(256 + len(merges) - 1)
                position += 2
            else:
                next_ids.append(ids[position])
                position += 1
        ids = next_ids
    return merges


def test_ties_choose_smallest_pair() -> None:
    tokenizer = BPETokenizer(vocab_size=257)
    tokenizer.train("aabb")
    assert tokenizer.merges == [(ord("a"), ord("a"))]


def test_overlapping_pair_replacement_is_left_to_right() -> None:
    tokenizer = BPETokenizer(vocab_size=257)
    tokenizer.train("aaa")
    assert tokenizer.merges == [(ord("a"), ord("a"))]
    assert tokenizer.encode("aaa") == [256, ord("a")]


def test_matches_slow_reference_on_handcrafted_and_random_texts() -> None:
    examples = ["", "aaa", "abab", "aabb", "banana bandana", "λ🙂λ café\n"]
    rng = random.Random(731)
    alphabet = "abcaλ🙂 "
    for _ in range(8):
        examples.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 90))))

    for text in examples:
        expected = slow_train(text, 266)
        tokenizer = BPETokenizer(vocab_size=266)
        tokenizer.train(text)
        assert tokenizer.merges == expected


def test_round_trip_unicode_and_empty_text() -> None:
    tokenizer = BPETokenizer(vocab_size=280)
    tokenizer.train("Hello, Shakespeare!\nλ 🙂")
    for text in ("", "Hello", "λ🙂", "A line\nwith accents: café", "🔬" * 5):
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_save_and_load(tmp_path) -> None:
    original = BPETokenizer(vocab_size=270)
    original.train("to be or not to be\nλ")
    path = tmp_path / "nested" / "tokenizer.json"
    original.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.vocab_size == original.vocab_size
    assert loaded.merges == original.merges
    assert loaded.encode("to be🙂") == original.encode("to be🙂")
    assert loaded.decode(loaded.encode("to be🙂")) == "to be🙂"
