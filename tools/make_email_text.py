"""Prepare a plain-text handoff email and a URL-encoded compose link."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from urllib.parse import quote


ZIP_NAME = "HW1_Muhammad_Ali_Tahirzadeh.zip"
RECIPIENT = "uluelifneh@gmail.com"
SUBJECT = "HW1 – Muhammad Ali Tahirzadeh"


def read_run_results(root: Path) -> tuple[float, float]:
    with (root / "runs.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = {row["run_id"]: row for row in rows}
    if "bigram" not in result:
        raise ValueError("runs.csv has no bigram baseline")
    gpt_rows = [row for run_id, row in result.items() if run_id != "bigram" and row.get("best_val_loss")]
    if not gpt_rows:
        raise ValueError("runs.csv has no completed GPT result")
    best_gpt = min(float(row["best_val_loss"]) for row in gpt_rows)
    bigram = float(result["bigram"]["best_val_loss"])
    return best_gpt, bigram


def build_email_text(root: Path) -> str:
    best_gpt, bigram = read_run_results(root)
    improvement = (bigram - best_gpt) / bigram * 100.0
    body = (
        "Dear Elif Nehir Ulu,\n\n"
        f"The zip {ZIP_NAME} contains the full HW1 submission. The best GPT validation loss was "
        f"{best_gpt:.4f} nats/token compared with the add-one bigram baseline at "
        f"{bigram:.4f} nats/token ({improvement:.2f}% lower). ai_disclosure.md is included, "
        "and I am available for the code discussion.\n\n"
        "Best regards,\n"
        "Muhammad Ali Tahirzadeh"
    )
    compose_url = (
        "https://mail.google.com/mail/?view=cm&fs=1"
        f"&to={quote(RECIPIENT, safe='')}"
        f"&su={quote(SUBJECT, safe='')}"
        f"&body={quote(body, safe='')}"
    )
    return (
        f"To: {RECIPIENT}\n"
        f"Subject: {SUBJECT}\n\n"
        f"{body}\n\n"
        f"Gmail compose link: {compose_url}\n"
    )


def verify_final_steps(root: Path, email_text: str) -> None:
    path = root / "FINAL_STEPS.md"
    content = path.read_text(encoding="utf-8")
    if email_text.rstrip("\n") not in content:
        raise ValueError("FINAL_STEPS.md does not contain the same email text")


def write_email_text(root: Path) -> Path:
    email_text = build_email_text(root)
    verify_final_steps(root, email_text)
    destination = root.parent / f"{ZIP_NAME.removesuffix('.zip')}_email.txt"
    with destination.open("w", encoding="utf-8", newline="") as handle:
        handle.write(email_text)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare the plain-text email handoff; this script never sends it.")
    parser.add_argument("--preview", action="store_true", help="print the prepared text without writing the handoff file")
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        email_text = build_email_text(root)
        if arguments.preview:
            print(email_text, end="")
            return 0
        verify_final_steps(root, email_text)
        destination = root.parent / f"{ZIP_NAME.removesuffix('.zip')}_email.txt"
        with destination.open("w", encoding="utf-8", newline="") as handle:
            handle.write(email_text)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"EMAIL TEXT CREATED: {destination}")
    print(email_text, end="")
    print("No message was sent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
