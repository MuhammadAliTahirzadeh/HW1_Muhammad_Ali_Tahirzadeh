import csv
import json
import math
from pathlib import Path

import pytest
import torch

from model import GPT, GPTConfig
from train import (
    LOG_COLUMNS,
    RUN_COLUMNS,
    _append_csv_row,
    _sample_windows,
    clip_grad_norm_manual,
    learning_rate,
    make_optimizer,
)


def test_learning_rate_schedule_key_steps() -> None:
    max_lr = 1e-3
    assert learning_rate(1, max_lr, 200, 3000) == pytest.approx(max_lr / 200)
    assert learning_rate(200, max_lr, 200, 3000) == pytest.approx(max_lr)
    expected_201 = max_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi / 2800)))
    assert learning_rate(201, max_lr, 200, 3000) == pytest.approx(expected_201)
    assert learning_rate(3000, max_lr, 200, 3000) == pytest.approx(0.1 * max_lr)
    with pytest.raises(ValueError):
        learning_rate(0, max_lr, 200, 3000)


def test_optimizer_splits_decay_by_parameter_rank() -> None:
    model = GPT(GPTConfig(vocab_size=32, block_size=8, n_layer=1, n_head=2, n_embd=16))
    optimizer = make_optimizer(model)
    assert [group["weight_decay"] for group in optimizer.param_groups] == [0.1, 0.0]
    decay_ids = {id(parameter) for parameter in optimizer.param_groups[0]["params"]}
    no_decay_ids = {id(parameter) for parameter in optimizer.param_groups[1]["params"]}
    all_ids = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert decay_ids.isdisjoint(no_decay_ids)
    assert decay_ids | no_decay_ids == all_ids
    assert all(parameter.ndim >= 2 for parameter in optimizer.param_groups[0]["params"])
    assert all(parameter.ndim < 2 for parameter in optimizer.param_groups[1]["params"])


def test_manual_global_gradient_clipping() -> None:
    first = torch.nn.Parameter(torch.zeros(1))
    second = torch.nn.Parameter(torch.zeros(1))
    first.grad = torch.tensor([3.0])
    second.grad = torch.tensor([4.0])
    original_norm = clip_grad_norm_manual([first, second], max_norm=1.0)
    assert float(original_norm) == pytest.approx(5.0)
    torch.testing.assert_close(first.grad, torch.tensor([0.6]))
    torch.testing.assert_close(second.grad, torch.tensor([0.8]))


def test_csv_column_names_and_replace_by_run_id(tmp_path) -> None:
    assert LOG_COLUMNS == ["step", "train_loss", "val_loss", "lr", "tokens_seen"]
    assert RUN_COLUMNS == [
        "run_id", "n_layer", "n_head", "n_embd", "block_size", "max_lr", "max_steps",
        "ablation", "params", "best_val_loss", "final_train_loss", "tokens_per_sec", "wall_time_min",
    ]
    path = tmp_path / "runs.csv"
    _append_csv_row(path, RUN_COLUMNS, {"run_id": "R", "params": 23}, key="run_id")
    _append_csv_row(path, RUN_COLUMNS, {"run_id": "R", "params": 24}, key="run_id")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == RUN_COLUMNS
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["params"] == "24"


def test_random_windows_are_shifted_targets() -> None:
    ids = torch.arange(100, dtype=torch.long)
    generator = torch.Generator().manual_seed(8)
    x, y = _sample_windows(ids, 4, 12, generator, torch.device("cpu"))
    assert x.shape == y.shape == (4, 12)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_all_experiment_configs_match_the_fixed_matrix() -> None:
    config_dir = Path(__file__).resolve().parents[2] / "configs"
    expected_names = {"S", "M", "L", "A1", "A2", "A3", "A4", "A5"}
    paths = {path.stem: path for path in config_dir.glob("*.json")}
    assert set(paths) == expected_names
    configs = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    assert all(config["run_id"] == name for name, config in configs.items())
    assert all(config["max_steps"] == 3000 for config in configs.values())
    assert all(config["warmup_steps"] == 200 for config in configs.values())
    assert all(config["eval_interval"] == 100 for config in configs.values())
    assert (configs["S"]["n_layer"], configs["S"]["n_head"], configs["S"]["n_embd"]) == (2, 2, 64)
    assert (configs["M"]["n_layer"], configs["M"]["n_head"], configs["M"]["n_embd"]) == (4, 4, 128)
    assert (configs["L"]["n_layer"], configs["L"]["n_head"], configs["L"]["n_embd"]) == (6, 6, 192)
    assert configs["A1"]["ablation"] == "no_pos_emb"
    assert configs["A2"]["ablation"] == "post_ln"
    assert (configs["A3"]["max_lr"], configs["A3"]["ablation"]) == (0.01, "max_lr_1e-2")
    assert (configs["A4"]["dropout"], configs["A4"]["ablation"]) == (0.0, "dropout_0.0")
    assert (configs["A5"]["block_size"], configs["A5"]["ablation"]) == (64, "block_size_64")
