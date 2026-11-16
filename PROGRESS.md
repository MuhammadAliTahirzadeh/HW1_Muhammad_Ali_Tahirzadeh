# Progress — Day 1 (2026-11-15)

## Paths and environment
- Parent: `C:\Users\Hp\hw1`
- Repository: `C:\Users\Hp\hw1\HW1_Muhammad_Ali_Tahirzadeh`
- Assignment PDF: found at `C:\Users\Hp\Downloads\HW1_Build_a_GPT_from_Scratch.pdf` and copied to `spec\HW1.pdf`.
- Dataset: Tiny Shakespeare downloaded to `data\input.txt` (1,115,394 characters, UTF-8).
- Python: 3.13.2 venv at `C:\Users\Hp\hw1\HW1_Muhammad_Ali_Tahirzadeh\.venv`; invoke `.venv\Scripts\python.exe` directly.
- Dependencies: torch 2.14.1+cu132, numpy, pandas, matplotlib, reportlab, pypdf, pytest installed; pinned CUDA torch wheel in `requirements.txt`.
- Hardware: 12th Gen Intel(R) Core(TM) i5-12450H, 12 logical cores, 15.7 GiB RAM, NVIDIA GeForce RTX 3050 Laptop GPU (4 GiB), NVIDIA driver 610.91 (CUDA UMD 13.3).
- Runtime device verified: CUDA available; `torch.cuda.get_device_name(0)` returned NVIDIA GeForce RTX 3050 Laptop GPU.
- `AGENTS.md` was compared with the marked block in the supplied request and matches exactly (20,732 characters).
- GitHub CLI is installed at `C:\Program Files\GitHub CLI\gh.exe` but is not on PATH. Authentication verified for `MuhammadAliTahirzadeh`; account id 222010477. Private repo created and `main` pushed to `https://github.com/MuhammadAliTahirzadeh/HW1_Muhammad_Ali_Tahirzadeh`.
- Git identity is set to `Muhammad Ali Tahirzadeh` and `222010477+MuhammadAliTahirzadeh@users.noreply.github.com`. The first seven commits used the fallback noreply address because `gh` was not found on PATH; subsequent commits use the ID-based address. Existing history was preserved without rewriting.

## Day 1 completed
- [x] Created repository layout, `AGENTS.md`, `PROGRESS.md`, `ASSUMPTIONS.md`, `BUGLOG.md`, `.gitignore`, `.gitattributes`, and `requirements.txt`.
- [x] Copied the PDF and downloaded the committed dataset.
- [x] Created the venv, installed requested dependencies, and verified CUDA.
- [x] Implemented deterministic byte-level BPE in `tokenizer.py`; tests compare with a slow reference, cover ties/overlaps, Unicode round trips, and save/load.
- [x] Trained `tokenizer.json` on only the first 90% of the text by character count; learned 768 merges for vocabulary size 1024. Sampled training and validation text round trips passed.
- [x] Implemented `model.py`, including Pre-LN and optional Post-LN/no-position variants, manual causal attention, tied output weights, and unique parameter counting.
- [x] Verified parameter counts: S=172672, M=936192, L=2880384, A1=919808.
- [x] Requested test suite: 15 passed in 4.40 seconds. The initial test run had two test defects; both corrections and their cause are recorded in `BUGLOG.md`.
- [x] Forbidden-source scan passed as part of pytest.
- [x] Committed and pushed Day 1 work to the private GitHub repository.

## Commit dates so far
- 2026-11-15: 9 real commits, all made today (including this progress update). The earlier commits are `c9d26ba`, `54ac5fc`, `5ee463c`, `92af7db`, `c84efaf`, `ad32689`, `342146e`, and `c5c7db2`.
- Overall schedule still needs at least two real commits on each of Days 2–5 to maintain the five-day spread.

## Background runs
- None. No training experiment was launched on Day 1.

## Next
- Day 1 exit criteria were met; Day 2 results and follow-up are recorded below.

## Day 2 progress (2026-11-16)
- [x] Read the session instructions, checked Git state and existing worker processes, pulled `origin/main`, and reran the existing tests (15 passed before today's work).
- [x] Implemented `train.py`: deterministic data/token-window RNGs, CUDA-first device selection, AdamW parameter groups, manual gradient clipping, warmup/cosine schedule, 50-batch fixed-seed validation, best model-only checkpoints, required CSV schemas, and isolated `--smoke` outputs.
- [x] Added tests for schedule values, parameter-group splitting, clipping, data windows, CSV headers/replacement, all eight fixed configs, and Windows worker PID detection. Final suite: 23 passed in 15.44 seconds.
- [x] Added configs S, M, L, A1–A5 with the specified 3000 steps, 200 warmup steps, 100-step evaluation interval, and fixed A4/A5 choices.
- [x] Ran the add-one bigram baseline; validation loss was 4.926096497412014 nats/token, and the `bigram` row is in `runs.csv` with 1,048,576 parameters.
- [x] Smoke-trained four steps on CUDA; the run wrote only to `scratch/`, produced two validation records, and left `logs/` and the main run table unchanged.
- [x] Added `tools/run_all.py` with sequential resume-by-run-id behavior, duplicate-worker refusal, detached Windows launch, PID/log tracking, and Windows execution-state keep-awake request.
- [x] Imported tokenizer, model, training, bigram, and queue modules without output or other import-time work.
- M benchmark: five warm-up steps, then 20 timed optimizer steps with CUDA synchronization; measured **44.638563 steps/sec**.
- Queue estimate: compute proxy `L*(12*d^2 + 4*T*d)` gives 27,375 M-equivalent optimizer steps, or 10.22 minutes at the measured M rate. Applying 20% for validation forwards and a 2x conservative runtime allowance gives **0.409 hours (about 24.5 minutes)** for all eight runs. This is an extrapolation, not a completed-run duration.
- [x] Detached queue launched at 2026-11-16 08:09:19 +04 and finished at 08:28:16 +04; PID 13180 was verified alive at launch, the log grew, and it ends with `Experiment queue reached the end.`
- [x] M completed: best validation loss 3.7550557374954225; throughput 173246.86446208862 tokens/sec; log and model-only checkpoint committed.
- [x] S completed: best validation loss 4.2527269268035885; throughput 344209.69969717646 tokens/sec; log and model-only checkpoint committed.
- [x] L, A1, A2, A3, A4, and A5 completed with finite losses. All eight config logs and model-only checkpoints are present; `runs.csv` contains one row for each GPT run plus bigram. Completed run artifacts are committed.
- Best GPT result is L at validation loss 3.6752039575576783 versus bigram at 4.926096497412014, a 25.39% improvement.
- The eight run rows sum to 17.870 minutes of per-run wall time; the full detached queue took 18.97 minutes including queue overhead, within the 0.409-hour conservative estimate.
- [x] Found and fixed the Windows venv PID mismatch in `tools/run_all.py`; `BUGLOG.md` records the symptom and fix commit `72b3153`.

## Day 2 commit dates
- 2026-11-16: 12 real commits including this progress update, all pushed. Day 2 commits: `b1cacfb`, `50638fd`, `d1196f1`, `40ef5a4`, `b188e42`, `72b3153`, `a0f1c03`, `9ca5bf5`, `2631b50`, `474a943`, `163f6c1`, plus this update.
- Overall schedule now has commits on two dates (Day 1: 9; Day 2: 12); make at least two more on each of Days 3–5.

## Day 2 background runs
- No active background run; PID file was removed after the queue completed.

## Next
- Day 2 exit criteria are met. In later sessions the run queue should be checked from `runs.csv`; all eight configured runs are complete.
