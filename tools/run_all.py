"""Launch the complete experiment queue in a detached, sleep-resistant worker."""

from __future__ import annotations

import argparse
import csv
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path


RUN_ORDER = ("M", "S", "L", "A1", "A2", "A3", "A4", "A5")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if handle:
            kernel32.CloseHandle(handle)
            return True
        return ctypes.get_last_error() == 5
    try:
        os.kill(pid, 0)
    except (OSError, ProcessLookupError):
        return False
    return True


def _read_completed(root: Path) -> set[str]:
    path = root / "runs.csv"
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return {row["run_id"] for row in reader if row.get("run_id")}


def _keep_awake(enable: bool) -> None:
    if os.name == "nt":
        continuous = 0x80000000
        system_required = 0x00000001
        state = continuous | system_required if enable else continuous
        result = ctypes.windll.kernel32.SetThreadExecutionState(state)
        if enable and not result:
            print("Warning: Windows rejected the execution-state request.", flush=True)


def worker(root: Path) -> int:
    pid_path = root / "scratch" / "run_all.pid"
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    print(f"Queue worker started: pid={os.getpid()}", flush=True)
    _keep_awake(True)
    try:
        for run_id in RUN_ORDER:
            if run_id in _read_completed(root):
                print(f"Skipping completed run {run_id}.", flush=True)
                continue
            config_path = root / "configs" / f"{run_id}.json"
            if not config_path.exists():
                print(f"Missing config: {config_path}", flush=True)
                continue
            command = [sys.executable, str(root / "train.py"), "--config", str(config_path)]
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            print(f"Starting run {run_id}: {' '.join(command)}", flush=True)
            completed = subprocess.run(command, cwd=root, env=env)
            if completed.returncode:
                print(f"Run {run_id} exited with status {completed.returncode}; continuing queue.", flush=True)
            else:
                print(f"Run {run_id} process finished.", flush=True)
        print("Experiment queue reached the end.", flush=True)
        return 0
    finally:
        _keep_awake(False)
        try:
            if pid_path.exists() and pid_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_path.unlink()
        except OSError:
            pass


def launch(root: Path, verify_seconds: float = 10.0) -> int:
    scratch = root / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    pid_path = scratch / "run_all.pid"
    log_path = scratch / "run_all.log"
    if pid_path.exists():
        try:
            old_pid = int(pid_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            old_pid = -1
        if _pid_alive(old_pid):
            raise RuntimeError(f"A run_all worker is already active (pid={old_pid}).")
        pid_path.unlink(missing_ok=True)

    with log_path.open("a", encoding="utf-8", newline="") as handle:
        handle.write(f"\nQueue launch requested at {time.strftime('%Y-%m-%d %H:%M:%S %z')}\n")
        handle.flush()
        size_before_worker = log_path.stat().st_size
        creationflags = (
            subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_NO_WINDOW
        ) if os.name == "nt" else 0
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )

    time.sleep(verify_seconds)
    try:
        worker_pid = int(pid_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        worker_pid = -1
    alive = _pid_alive(worker_pid)
    grew = log_path.exists() and log_path.stat().st_size > size_before_worker
    if not alive or not grew:
        try:
            if worker_pid > 0 and pid_path.exists() and pid_path.read_text(encoding="utf-8").strip() == str(worker_pid):
                pid_path.unlink()
        except OSError:
            pass
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        raise RuntimeError(
            f"Detached worker verification failed (worker_pid={worker_pid}, alive={alive}, log_grew={grew}).\n"
            + "\n".join(lines)
        )
    print(f"Detached queue worker confirmed: pid={worker_pid}; log={log_path}; log_grew={grew}")
    return worker_pid


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all assignment experiments sequentially.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if arguments.worker:
        raise SystemExit(worker(root))
    launch(root)


if __name__ == "__main__":
    main()
