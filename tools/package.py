"""Validate the submission and build the exact hand-in archive."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from pypdf import PdfReader


STUDENT_NAME = "Muhammad Ali Tahirzadeh"
ZIP_BASE = "HW1_Muhammad_Ali_Tahirzadeh"
EXPECTED_RUNS = {"S", "M", "L", "A1", "A2", "A3", "A4", "A5"}
ROOT_MODULES = ("tokenizer.py", "model.py", "train.py", "bigram.py", "generate.py")


def run_command(root: Path, *arguments: str) -> str:
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    result = subprocess.run(
        list(arguments),
        cwd=root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or f"Command failed: {arguments[0]}")
    return result.stdout


def git_log_text(root: Path) -> str:
    return run_command(root, "git", "log", "--stat", "--date=iso")


def git_history(root: Path) -> list[tuple[str, str]]:
    output = run_command(root, "git", "log", "--format=%H%x09%cs")
    rows = []
    for line in output.splitlines():
        if line.strip():
            commit_hash, day = line.split("\t", maxsplit=1)
            rows.append((commit_hash, day))
    return rows


def history_shortfalls(history: list[tuple[str, str]]) -> list[str]:
    days = {day for _, day in history}
    shortfalls = []
    if len(history) < 10:
        shortfalls.append(f"{len(history)} commits found; 10 required")
    if len(days) < 5:
        shortfalls.append(f"{len(days)} distinct commit dates found; 5 required")
    return shortfalls


def source_python_files(root: Path) -> list[Path]:
    paths = [path for path in root.glob("*.py") if path.is_file()]
    tools_root = root / "tools"
    if tools_root.exists():
        paths.extend(path for path in tools_root.rglob("*.py") if path.is_file())
    return sorted(paths)


def check_forbidden_source(root: Path) -> None:
    forbidden = (
        "nn." + "Multihead" + "Attention",
        "nn." + "Trans" + "former",
        "scaled_dot_product_" + "attention",
        "trans" + "formers",
        "tik" + "token",
        "token" + "izers",
        "sentence" + "piece",
        "min" + "bpe",
        "Trans" + "former",
    )
    violations = []
    for path in source_python_files(root):
        content = path.read_text(encoding="utf-8")
        for term in forbidden:
            if term in content:
                violations.append(f"{path.relative_to(root)} contains a prohibited source string")
    if violations:
        raise ValueError("Forbidden-source scan failed: " + "; ".join(violations))


def check_imports_are_silent(root: Path) -> None:
    import_code = "import tokenizer, model, train, bigram, generate"
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", import_code],
        cwd=root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode or result.stdout or result.stderr:
        raise ValueError(
            "Module import check failed: "
            f"exit={result.returncode}, stdout={result.stdout!r}, stderr={result.stderr!r}"
        )


def read_results(root: Path) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    with (root / "runs.csv").open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "run_id" not in reader.fieldnames or "best_val_loss" not in reader.fieldnames:
            raise ValueError("runs.csv is missing required result columns")
        rows = list(reader)
    by_id: dict[str, dict[str, str]] = {}
    for row in rows:
        run_id = row["run_id"]
        if run_id in by_id:
            raise ValueError(f"Duplicate run row: {run_id}")
        by_id[run_id] = row
    if not EXPECTED_RUNS.issubset(by_id) or "bigram" not in by_id or len(by_id) < 9:
        raise ValueError("runs.csv must contain all eight GPT runs and the bigram baseline")
    return rows, by_id


def expected_archive_files(root: Path) -> list[tuple[Path | None, str]]:
    files: list[tuple[Path | None, str]] = []
    for name in ROOT_MODULES:
        files.append((root / name, name))
    files.append((root / "tokenizer.json", "tokenizer.json"))

    config_paths = sorted((root / "configs").glob("*.json"))
    config_ids = {path.stem for path in config_paths}
    if config_ids != EXPECTED_RUNS:
        raise ValueError(f"Expected the eight run configs; found {sorted(config_ids)}")
    for path in config_paths:
        files.append((path, f"configs/{path.name}"))

    logs_root = root / "logs"
    log_paths = sorted(path for path in logs_root.iterdir() if path.is_file())
    allowed_logs = {f"{run_id}.csv" for run_id in EXPECTED_RUNS} | {"speedup_M.csv"}
    unexpected_logs = {path.name for path in log_paths} - allowed_logs
    if unexpected_logs:
        raise ValueError(f"Unexpected files in logs/: {sorted(unexpected_logs)}")
    for run_id in sorted(EXPECTED_RUNS):
        path = logs_root / f"{run_id}.csv"
        if not path.is_file():
            raise ValueError(f"Missing log for {run_id}")
    for path in log_paths:
        files.append((path, f"logs/{path.name}"))

    for name in ("runs.csv", "samples.txt", "report.pdf", "ai_disclosure.md"):
        files.append((root / name, name))
    return files


def check_text_placeholders(files: list[tuple[Path | None, str]], root: Path) -> None:
    placeholder_prefix = "[" + "STUDENT"
    placeholder_marker = "<" + "<"
    for path, archive_name in files:
        if path is None or path.suffix.lower() == ".pdf":
            continue
        content = path.read_text(encoding="utf-8")
        if placeholder_prefix in content or placeholder_marker in content:
            raise ValueError(f"Unresolved placeholder found in {archive_name}")
    report_text = "\n".join(page.extract_text() or "" for page in PdfReader(str(root / "report.pdf")).pages)
    if placeholder_prefix in report_text or placeholder_marker in report_text:
        raise ValueError("Unresolved placeholder found in report.pdf")


def check_report(root: Path) -> tuple[int, int]:
    reader = PdfReader(str(root / "report.pdf"))
    page_texts = [page.extract_text() or "" for page in reader.pages]
    if not page_texts:
        raise ValueError("report.pdf contains no pages")
    first_line = next((line.strip() for line in page_texts[0].splitlines() if line.strip()), "")
    if first_line != STUDENT_NAME:
        raise ValueError(f"report.pdf first line is {first_line!r}, expected {STUDENT_NAME!r}")
    appendix_page = next(
        (index for index, text in enumerate(page_texts) if "Appendix: Specification notes" in text),
        len(page_texts),
    )
    main_pages = appendix_page
    if main_pages > 4:
        raise ValueError(f"report.pdf main text is {main_pages} pages; maximum is four")
    return len(reader.pages), main_pages


def check_clean_tree(root: Path) -> None:
    status = run_command(root, "git", "status", "--porcelain", "--untracked-files=all")
    if status:
        raise ValueError("Git tree must be clean before packaging:\n" + status)


def check_history(history: list[tuple[str, str]], accept_short_history: bool) -> None:
    shortfalls = history_shortfalls(history)
    if not shortfalls:
        return
    message = "; ".join(shortfalls)
    if not accept_short_history:
        raise ValueError("SHORT HISTORY: " + message + ". Use --accept-short-history only to build with the shortfall stated.")
    print("SHORT HISTORY WARNING: " + message + ". The archive will contain the truthful git log.", flush=True)


def verify_archive(archive_path: Path) -> None:
    prefix = ZIP_BASE + "/"
    with zipfile.ZipFile(archive_path, "r") as archive:
        names = archive.namelist()
        expected = {
            prefix,
            prefix + "configs/",
            prefix + "logs/",
            *(prefix + name for name in ROOT_MODULES),
            prefix + "tokenizer.json",
            prefix + "runs.csv",
            prefix + "samples.txt",
            prefix + "git_log.txt",
            prefix + "report.pdf",
            prefix + "ai_disclosure.md",
        }
        expected.update(prefix + f"configs/{run_id}.json" for run_id in EXPECTED_RUNS)
        expected.update(prefix + f"logs/{run_id}.csv" for run_id in EXPECTED_RUNS)
        if prefix + "logs/speedup_M.csv" in names:
            expected.add(prefix + "logs/speedup_M.csv")
        actual = set(names)
        if actual != expected or len(names) != len(actual):
            raise ValueError(
                "Archive layout mismatch: "
                f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}, duplicate_entries={len(names) != len(actual)}"
            )


def verify_extracted_layout(archive_path: Path, root: Path) -> None:
    scratch = root / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="package-check-", dir=scratch) as temporary_dir:
        extraction_root = Path(temporary_dir)
        with zipfile.ZipFile(archive_path, "r") as archive:
            archive.extractall(extraction_root)
        submission = extraction_root / ZIP_BASE
        if not submission.is_dir():
            raise ValueError("The extracted archive has no required top-level folder")
        expected_top = {
            *ROOT_MODULES,
            "tokenizer.json",
            "configs",
            "logs",
            "runs.csv",
            "samples.txt",
            "git_log.txt",
            "report.pdf",
            "ai_disclosure.md",
        }
        actual_top = {path.name for path in submission.iterdir()}
        if actual_top != expected_top:
            raise ValueError(
                f"Extracted top-level mismatch: missing={sorted(expected_top - actual_top)}, "
                f"extra={sorted(actual_top - expected_top)}"
            )
        extracted_configs = {path.name for path in (submission / "configs").iterdir()}
        expected_configs = {f"{run_id}.json" for run_id in EXPECTED_RUNS}
        if extracted_configs != expected_configs:
            raise ValueError("Extracted configs/ does not contain exactly the eight run configs")
        extracted_logs = {path.name for path in (submission / "logs").iterdir()}
        expected_logs = {f"{run_id}.csv" for run_id in EXPECTED_RUNS}
        if "speedup_M.csv" in extracted_logs:
            expected_logs.add("speedup_M.csv")
        if extracted_logs != expected_logs:
            raise ValueError("Extracted logs/ does not match the run logs and optional speedup log")
        unexpected_nested = [
            path.relative_to(submission).as_posix()
            for path in submission.rglob("*")
            if path.is_file() and path.parent.name not in {ZIP_BASE, "configs", "logs"}
        ]
        if unexpected_nested:
            raise ValueError(f"Unexpected extracted nested files: {unexpected_nested}")


def build_package(root: Path, accept_short_history: bool = False) -> Path:
    rows, by_id = read_results(root)
    config_paths = sorted((root / "configs").glob("*.json"))
    for path in config_paths:
        if path.stem not in by_id:
            raise ValueError(f"No runs.csv row for config {path.stem}")
        if not (root / "logs" / f"{path.stem}.csv").is_file():
            raise ValueError(f"No log for config {path.stem}")
    files = expected_archive_files(root)
    for path, _ in files:
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)

    check_forbidden_source(root)
    check_imports_are_silent(root)
    check_text_placeholders(files, root)
    page_count, main_pages = check_report(root)
    check_clean_tree(root)
    history = git_history(root)
    check_history(history, accept_short_history)
    log_text = git_log_text(root)
    if not log_text:
        raise ValueError("git log returned no history")

    output = root.parent / f"{ZIP_BASE}.zip"
    with tempfile.NamedTemporaryFile(prefix=ZIP_BASE + "_", suffix=".tmp", dir=root.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with zipfile.ZipFile(temporary_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            archive.writestr(ZIP_BASE + "/", "")
            archive.writestr(ZIP_BASE + "/configs/", "")
            archive.writestr(ZIP_BASE + "/logs/", "")
            for path, archive_name in files:
                assert path is not None
                archive.write(path, arcname=ZIP_BASE + "/" + archive_name)
            archive.writestr(ZIP_BASE + "/git_log.txt", log_text)
        verify_archive(temporary_path)
        os.replace(temporary_path, output)
        verify_archive(output)
        verify_extracted_layout(output, root)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print(f"PACKAGE OK: {output}")
    print(f"REPORT OK: {page_count} total pages; {main_pages} main pages; first line is {STUDENT_NAME}.")
    print(f"RUNS OK: {len(rows)} rows, including eight GPT runs and bigram.")
    print(f"ARCHIVE OK: exact layout verified ({ZIP_BASE}/).")
    print(f"HISTORY: {len(history)} commits on {len({day for _, day in history})} distinct dates.")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and package the HW1 submission.")
    parser.add_argument("--accept-short-history", action="store_true")
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        build_package(root, accept_short_history=arguments.accept_short_history)
    except (FileNotFoundError, RuntimeError, ValueError, zipfile.BadZipFile) as error:
        print(f"PACKAGE FAILED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
