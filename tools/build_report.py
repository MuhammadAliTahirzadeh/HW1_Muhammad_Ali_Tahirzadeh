"""Collect traceable experiment facts and build the concise PDF report."""

from __future__ import annotations

import csv
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


GPT_RUNS = ("S", "M", "L", "A1", "A2", "A3", "A4", "A5")
LOG_COLUMNS = ("step", "train_loss", "val_loss", "lr", "tokens_seen")
RUN_COLUMNS = (
    "run_id",
    "n_layer",
    "n_head",
    "n_embd",
    "block_size",
    "max_lr",
    "max_steps",
    "ablation",
    "params",
    "best_val_loss",
    "final_train_loss",
    "tokens_per_sec",
    "wall_time_min",
)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def git_output(root: Path, *args: str) -> str:
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.strip()


def collect_facts(root: Path) -> dict[str, object]:
    run_header, run_rows = read_csv(root / "runs.csv")
    if tuple(run_header) != RUN_COLUMNS:
        raise ValueError(f"Unexpected runs.csv columns: {run_header}")
    runs = {row["run_id"]: row for row in run_rows}
    expected_ids = {"bigram", *GPT_RUNS}
    if set(runs) != expected_ids:
        raise ValueError(f"Expected runs {sorted(expected_ids)}, found {sorted(runs)}")

    configs = sorted((root / "configs").glob("*.json"))
    config_ids = {path.stem for path in configs}
    if config_ids != set(GPT_RUNS):
        raise ValueError(f"Unexpected config set: {sorted(config_ids)}")

    log_data: dict[str, dict[str, object]] = {}
    parameter_checks: dict[str, dict[str, int | bool]] = {}
    for run_id in GPT_RUNS:
        with (root / "configs" / f"{run_id}.json").open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        if config.get("run_id") != run_id:
            raise ValueError(f"Config name and run_id differ for {run_id}")
        log_path = root / "logs" / f"{run_id}.csv"
        if not log_path.is_file():
            raise FileNotFoundError(f"Missing log for {run_id}")
        log_header, log_rows = read_csv(log_path)
        if tuple(log_header) != LOG_COLUMNS or not log_rows:
            raise ValueError(f"Invalid or empty log for {run_id}")

        finite_rows = [row for row in log_rows if math.isfinite(float(row["val_loss"]))]
        if not finite_rows:
            raise ValueError(f"No finite validation values in {run_id}")
        best_row = min(finite_rows, key=lambda row: float(row["val_loss"]))
        best_value = float(best_row["val_loss"])
        if not math.isclose(best_value, float(runs[run_id]["best_val_loss"]), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"Best validation value mismatch for {run_id}")
        final_train = float(log_rows[-1]["train_loss"])
        if not math.isclose(final_train, float(runs[run_id]["final_train_loss"]), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"Final training value mismatch for {run_id}")

        layers = int(config["n_layer"])
        width = int(config["n_embd"])
        context = int(config["block_size"])
        vocabulary = 1024
        position_count = 0 if config.get("ablation") == "no_pos_emb" else context * width
        formula_params = vocabulary * width + position_count + layers * (12 * width * width + 4 * width) + 2 * width
        recorded_params = int(runs[run_id]["params"])
        parameter_checks[run_id] = {
            "formula_params": formula_params,
            "recorded_params": recorded_params,
            "matches": formula_params == recorded_params,
        }
        if formula_params != recorded_params:
            raise ValueError(f"Parameter count mismatch for {run_id}")

        log_data[run_id] = {
            "best_step": int(best_row["step"]),
            "best_val_loss": best_value,
            "final_step": int(log_rows[-1]["step"]),
            "final_train_loss": final_train,
            "evaluation_rows": len(log_rows),
            "finite_validation_rows": len(finite_rows),
        }

    missing_logs = [run_id for run_id in GPT_RUNS if not (root / "logs" / f"{run_id}.csv").is_file()]
    if missing_logs:
        raise ValueError(f"Missing logs: {missing_logs}")

    text = (root / "data" / "input.txt").read_text(encoding="utf-8")
    split_at = int(len(text) * 0.9)
    validation_text = text[split_at:]
    validation_bytes = len(validation_text.encode("utf-8"))
    from tokenizer import BPETokenizer

    tokenizer = BPETokenizer.load(root / "tokenizer.json")
    validation_token_count = len(tokenizer.encode(validation_text))
    if validation_token_count == 0:
        raise ValueError("Validation text encoded to no tokens")

    pieces = [bytes((value,)) for value in range(256)]
    first_merges = []
    for index, (left, right) in enumerate(tokenizer.merges):
        merged = pieces[left] + pieces[right]
        if index < 10:
            first_merges.append(
                {
                    "rank": index + 1,
                    "pair": [left, right],
                    "bytes_repr": repr(merged),
                }
            )
        pieces.append(merged)

    speed_header, speed_rows = read_csv(root / "logs" / "speedup_M.csv")
    expected_speed_header = (
        "device_name",
        "uncached_median_seconds",
        "uncached_tokens_per_sec",
        "cached_median_seconds",
        "cached_tokens_per_sec",
        "speedup_ratio",
    )
    if tuple(speed_header) != expected_speed_header:
        raise ValueError(f"Unexpected speedup columns: {speed_header}")
    if not speed_rows:
        raise ValueError("Missing M speed benchmark row")
    speedup = {
        "device_name": speed_rows[0]["device_name"],
        **{key: float(value) for key, value in speed_rows[0].items() if key != "device_name"},
    }

    buglog_text = (root / "BUGLOG.md").read_text(encoding="utf-8")
    bug_entries = [line[2:] for line in buglog_text.splitlines() if line.startswith("- ")]
    match = re.search(r"(?m)^- Queue PID bug:.*?Fix commit: `([0-9a-f]{7,40})`", buglog_text)
    if not match:
        raise ValueError("BUGLOG.md does not identify the PID fix commit")
    r1_commit = git_output(root, "rev-parse", f"--short=7", match.group(1))

    git_lines = git_output(root, "log", "--date=iso-strict", "--format=%H%x09%ad%x09%s").splitlines()
    commits = []
    for line in git_lines:
        commit_hash, commit_date, subject = line.split("\t", maxsplit=2)
        commits.append({"hash": commit_hash, "date": commit_date, "subject": subject})

    results: dict[str, dict[str, object]] = {}
    for run_id in ("bigram", *GPT_RUNS):
        row = runs[run_id]
        results[run_id] = {
            "params": int(row["params"]),
            "best_val_loss": float(row["best_val_loss"]),
            "final_train_loss": float(row["final_train_loss"]) if row["final_train_loss"] else None,
            "tokens_per_sec": float(row["tokens_per_sec"]) if row["tokens_per_sec"] else None,
            "wall_time_min": float(row["wall_time_min"]) if row["wall_time_min"] else None,
        }

    best_gpt = min(GPT_RUNS, key=lambda run_id: results[run_id]["best_val_loss"])
    bigram_loss = float(results["bigram"]["best_val_loss"])
    best_loss = float(results[best_gpt]["best_val_loss"])
    improvement_pct = (bigram_loss - best_loss) / bigram_loss * 100.0
    a3_lr = float(runs["A3"]["max_lr"])
    m_lr = float(runs["M"]["max_lr"])
    if not math.isclose(a3_lr / m_lr, 10.0):
        raise ValueError("A3 and M learning rates do not match the stated comparison")
    sample_text = (root / "samples.txt").read_text(encoding="utf-8")
    sample_seeds = [int(value) for value in re.findall(r"(?m)^--- Seed (\d+) ---$", sample_text)]
    if not sample_seeds:
        raise ValueError("samples.txt has no generated sample sections")

    facts: dict[str, object] = {
        "source_files": ["runs.csv", "logs/*.csv", "configs/*.json", "tokenizer.json", "data/input.txt", "samples.txt", "BUGLOG.md", "git log"],
        "run_results": results,
        "best_val_losses": {run_id: results[run_id]["best_val_loss"] for run_id in ("bigram", *GPT_RUNS)},
        "log_facts": log_data,
        "parameter_checks": parameter_checks,
        "integrity": {
            "config_ids": sorted(config_ids),
            "run_ids": sorted(runs),
            "missing_logs": missing_logs,
            "all_configs_have_logs": not missing_logs,
            "a3_kept": "A3" in runs and (root / "logs" / "A3.csv").is_file(),
        },
        "validation_token_stats": {
            "validation_utf8_bytes": validation_bytes,
            "validation_token_count": validation_token_count,
            "bytes_per_token": validation_bytes / validation_token_count,
        },
        "first_ten_merges": first_merges,
        "sample_generation": {"seeds": sample_seeds, "count": len(sample_seeds)},
        "speedup": speedup,
        "a3_to_m_learning_rate_ratio": a3_lr / m_lr,
        "r1_fix_commit": r1_commit,
        "commit_hashes": commits,
        "buglog": {"entries": bug_entries, "full_text": buglog_text},
        "best_gpt_run": best_gpt,
        "gpt_improvement_over_bigram_pct": improvement_pct,
    }
    return facts


def build_table(rows: list[list[object]], widths: list[float], font_size: float = 7.4) -> Table:
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#24455f")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("LEADING", (0, 0), (-1, -1), font_size + 1.5),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#aab5bf")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f6")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def make_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("ReportTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=colors.HexColor("#24455f"), spaceAfter=10, alignment=TA_CENTER),
        "name": ParagraphStyle("StudentName", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=15, leading=18, textColor=colors.HexColor("#24455f"), spaceAfter=5),
        "h2": ParagraphStyle("Section", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=colors.HexColor("#24455f"), spaceBefore=7, spaceAfter=5),
        "body": ParagraphStyle("BodyTextCompact", parent=base["BodyText"], fontName="Helvetica", fontSize=8.35, leading=11.2, spaceAfter=6),
        "caption": ParagraphStyle("Caption", parent=base["BodyText"], fontName="Helvetica-Oblique", fontSize=7.7, leading=9.5, textColor=colors.HexColor("#4e5b66"), spaceAfter=5, alignment=TA_CENTER),
    }


def scaled_image(path: Path, width: float) -> Image:
    pixel_width, pixel_height = ImageReader(str(path)).getSize()
    return Image(str(path), width=width, height=width * pixel_height / pixel_width)


def build_report(root: Path) -> Path:
    facts = collect_facts(root)
    result_data = facts["run_results"]
    log_data = facts["log_facts"]
    merge_rows = facts["first_ten_merges"]
    a3_loss = float(result_data["A3"]["best_val_loss"])
    m_loss = float(result_data["M"]["best_val_loss"])
    a1_loss = float(result_data["A1"]["best_val_loss"])
    a1_delta = a1_loss - m_loss
    a3_gap = abs(a3_loss - m_loss)
    merge_text = "; ".join(f"{item['rank']}: {item['bytes_repr']}" for item in merge_rows)
    template = (root / "tools" / "report_text.md").read_text(encoding="utf-8")
    values = {
        "best_run": facts["best_gpt_run"],
        "best_loss": float(result_data[facts["best_gpt_run"]]["best_val_loss"]),
        "improvement_pct": float(facts["gpt_improvement_over_bigram_pct"]),
        "bigram_loss": float(result_data["bigram"]["best_val_loss"]),
        "r1_commit": facts["r1_fix_commit"],
        "a3_loss": a3_loss,
        "a3_step": int(log_data["A3"]["best_step"]),
        "m_loss": m_loss,
        "m_step": int(log_data["M"]["best_step"]),
        "a3_gap": a3_gap,
        "a1_loss": a1_loss,
        "a1_delta": a1_delta,
        "l_best_step": int(log_data["L"]["best_step"]),
        "first_merges": merge_text,
        "merge_count": len(merge_rows),
        "sample_count": int(facts["sample_generation"]["count"]),
        "lr_ratio": float(facts["a3_to_m_learning_rate_ratio"]),
        "bytes_per_token": float(facts["validation_token_stats"]["bytes_per_token"]),
    }
    rendered_text = template.format(**values)
    lines = rendered_text.splitlines()
    if not lines or lines[0].strip() != "Muhammad Ali Tahirzadeh":
        raise ValueError("The report text must start with the student's full name")

    styles = make_styles()
    story = [Paragraph(escape(lines[0].strip()), styles["name"]), Spacer(1, 2)]
    result_rows: list[list[object]] = [["Run", "Params", "Best val loss", "Final train loss", "Train tokens/s"]]
    for run_id in ("bigram", *GPT_RUNS):
        row = result_data[run_id]
        result_rows.append(
            [
                run_id,
                f"{int(row['params']):,}",
                f"{float(row['best_val_loss']):.4f}",
                f"{float(row['final_train_loss']):.4f}" if row["final_train_loss"] is not None else "-",
                f"{float(row['tokens_per_sec']):,.0f}" if row["tokens_per_sec"] is not None else "-",
            ]
        )
    speed = facts["speedup"]
    speed_rows = [
        ["Device", "Uncached tok/s", "Cached tok/s", "Ratio"],
        [
            str(speed["device_name"]),
            f"{float(speed['uncached_tokens_per_sec']):.1f}",
            f"{float(speed['cached_tokens_per_sec']):.1f}",
            f"{float(speed['speedup_ratio']):.3f}x",
        ],
    ]

    curve_path = root / "figures" / "validation_loss_curves.png"
    size_path = root / "figures" / "size_vs_validation_loss.png"
    if not curve_path.is_file() or not size_path.is_file():
        raise FileNotFoundError("Run tools/make_figures.py before building the report")

    for line in lines[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped == "[[RESULTS_TABLE]]":
            story.append(build_table(result_rows, [48, 75, 91, 91, 106], 7.2))
            story.append(Spacer(1, 7))
        elif stripped == "[[SPEEDUP_TABLE]]":
            story.append(Paragraph("Greedy generation benchmark from logs/speedup_M.csv:", styles["body"]))
            story.append(build_table(speed_rows, [235, 92, 92, 62], 7.0))
            story.append(Spacer(1, 5))
        elif stripped == "[[FIGURES_START]]" or stripped == "[[ANSWERS_START]]" or stripped == "[[APPENDIX_START]]":
            story.append(PageBreak())
        elif stripped == "[[FIGURE_CURVES]]":
            story.append(scaled_image(curve_path, 7.0 * inch))
            story.append(Spacer(1, 5))
        elif stripped == "[[FIGURE_SIZE]]":
            story.append(scaled_image(size_path, 6.4 * inch))
            story.append(Spacer(1, 5))
        elif stripped.startswith("# "):
            story.append(Paragraph(escape(stripped[2:]), styles["title"]))
        elif stripped.startswith("## "):
            story.append(Paragraph(escape(stripped[3:]), styles["h2"]))
        else:
            story.append(Paragraph(escape(stripped), styles["body"]))

    output = root / "report.pdf"
    doc = SimpleDocTemplate(
        str(output),
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.58 * inch,
        title="HW1 - Build a GPT from Scratch",
        author="Muhammad Ali Tahirzadeh",
    )

    doc.build(story)
    pdf = PdfReader(str(output))
    extracted = [page.extract_text() or "" for page in pdf.pages]
    first_line = next((line.strip() for line in extracted[0].splitlines() if line.strip()), "") if extracted else ""
    if first_line != "Muhammad Ali Tahirzadeh":
        raise ValueError(f"Unexpected first line in report: {first_line!r}")
    appendix_index = next((index for index, page_text in enumerate(extracted) if "Appendix: Specification notes" in page_text), None)
    if appendix_index is None:
        raise ValueError("Specification notes appendix was not found")
    main_pages = appendix_index
    if main_pages > 4:
        raise ValueError(f"Main report uses {main_pages} pages; maximum is 4")
    facts["report"] = {"page_count": len(pdf.pages), "main_pages": main_pages, "first_line": first_line}
    write_json(root / "tools" / "facts.json", facts)
    return output


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    print(build_report(root))


if __name__ == "__main__":
    main()
