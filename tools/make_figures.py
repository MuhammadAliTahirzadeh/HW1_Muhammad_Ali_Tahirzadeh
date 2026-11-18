"""Create the required training and model-size figures from recorded results."""

from __future__ import annotations

import csv
from pathlib import Path


GPT_RUNS = ("S", "M", "L", "A1", "A2", "A3", "A4", "A5")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def make_figures(root: Path) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    results = {row["run_id"]: row for row in read_rows(root / "runs.csv")}

    fig, axis = plt.subplots(figsize=(10.5, 6.2))
    for run_id in GPT_RUNS:
        log_rows = read_rows(root / "logs" / f"{run_id}.csv")
        steps = [int(row["step"]) for row in log_rows]
        losses = [float(row["val_loss"]) for row in log_rows]
        axis.plot(steps, losses, linewidth=1.7, label=run_id)
    baseline = float(results["bigram"]["best_val_loss"])
    axis.axhline(
        baseline,
        color="#222222",
        linestyle="--",
        linewidth=1.4,
        label="Bigram baseline (single validation value)",
    )
    axis.set(title="Validation loss during training", xlabel="Training step", ylabel="Validation loss (nats/token)")
    axis.grid(True, alpha=0.25)
    axis.legend(ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    curve_path = output / "validation_loss_curves.png"
    fig.savefig(curve_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    size_rows = [results[run_id] for run_id in ("S", "M", "L")]
    params = [int(row["params"]) for row in size_rows]
    best_losses = [float(row["best_val_loss"]) for row in size_rows]
    fig, axis = plt.subplots(figsize=(7.8, 5.4))
    axis.plot(params, best_losses, color="#315a7d", linewidth=1.5, alpha=0.8)
    axis.scatter(params, best_losses, s=70, color="#d26742", zorder=3)
    for row, x, y in zip(size_rows, params, best_losses, strict=True):
        axis.annotate(row["run_id"], (x, y), xytext=(7, 7), textcoords="offset points", fontsize=10)
    axis.set_xscale("log")
    axis.set(
        title="Best validation loss by model size",
        xlabel="Unique parameters (log scale)",
        ylabel="Best validation loss (nats/token)",
    )
    axis.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    size_path = output / "size_vs_validation_loss.png"
    fig.savefig(size_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return curve_path, size_path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    for path in make_figures(root):
        print(path)


if __name__ == "__main__":
    main()
