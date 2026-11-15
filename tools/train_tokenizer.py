"""Train the assignment tokenizer on only the training character split."""

from pathlib import Path

from tokenizer import BPETokenizer


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    with (root / "data" / "input.txt").open("r", encoding="utf-8") as handle:
        text = handle.read()
    split_at = int(len(text) * 0.9)
    train_text = text[:split_at]
    tokenizer = BPETokenizer(vocab_size=1024)
    tokenizer.train(train_text)
    if len(tokenizer.merges) != 768:
        raise RuntimeError(f"Expected 768 merges, learned {len(tokenizer.merges)}")
    tokenizer.save(root / "tokenizer.json")
    print(f"Saved tokenizer.json with {len(tokenizer.merges)} merges from {len(train_text)} training characters.")


if __name__ == "__main__":
    main()
