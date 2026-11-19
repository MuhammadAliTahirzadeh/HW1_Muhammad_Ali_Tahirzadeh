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

## Day 3 progress (2026-11-17)
- [x] Session start completed: read instructions/progress, pulled `origin/main`, reran existing tests, checked processes and confirmed no active queue or stale PID file. All Day 2 run artifacts were committed and pushed.
- [x] Added optional per-layer K/V caching to `model.py`; the plain forward call still returns exactly `(logits, loss)`. Cached incremental logits match full-context logits with and without position embeddings and in Post-LN mode.
- [x] Implemented `generate.py`: greedy argmax, seeded sampling, top-k then renormalized top-p, cache/no-cache modes, validation errors, and previous model-mode restoration.
- [x] Generation and cache tests cover greedy identity, hand-made top-k/top-p masks, renormalization, invalid inputs, seeded sampling, mode restore, and position offset.
- [x] M generation benchmark ran one warm-up and five timed repeats per mode with CUDA synchronization. On the NVIDIA GeForce RTX 3050 Laptop GPU: uncached median 0.6150486999977147 s (195.10650132330312 tokens/s), cached median 0.5484561999983271 s (218.7959585475851 tokens/s), ratio 1.121418082245384. Saved to `logs/speedup_M.csv`.
- [x] Sanity-checked all completed runs: parameter counts match the formula; all 8 logs have 30 finite evaluation rows and final train losses match `runs.csv`; validation curves descend overall and end close to their best values.
- [x] Best GPT validation loss remains L=3.6752039575576783 versus bigram=4.926096497412014, 25.39% lower.
- [x] Started `tools/EXPLAIN_GUIDE.md` in Azerbaijani with explanations of tokenizer, model, train, generate, oral-defense questions, and run-backed A1–A5 observations.
- [x] Final Day 3 test suite: 36 passed in 17.24 seconds. Seven project modules imported without output or import-time work.
- No new implementation bug was found during Day 3; no new BUGLOG entry was needed.

## Day 3 commit dates
- 2026-11-17: 5 real commits including this progress update, all pushed: `02b4de9`, `4ab2292`, `e3f4e30`, `190b920`, plus this update.
- Commit dates currently span Day 1 (9), Day 2 (12), and Day 3 (5). Keep at least two commits on each of Days 4 and 5.

## Day 3 background runs
- No active queue. The eight-run experiment queue completed on 2026-11-16 at 08:28:16 +04; there is no remaining queue or finish-time estimate.

## Next
- Day 3 tasks are complete. Continue with only the named Day 4 tasks in the next session.

## Day 4 progress (2026-11-18)
- [x] Session start: read AGENTS.md and PROGRESS.md, checked `git status` and recent history, confirmed the branch was up to date with origin, and reran the current suite: 36 passed in 12.86 seconds.
- [x] Checked the queue: no worker or PID file is active. The eight-run queue finished on Day 2; all eight configs have a matching log and a row in `runs.csv`, alongside the bigram baseline. Each GPT log has 30 evaluation rows. A3 is retained; its recorded validation losses are finite.
- [x] Rechecked parameter counts against the model formula for S, M, L, and A1-A5; all match.
- [x] Added `tools/make_figures.py` and created both requested plots in `figures/`. The validation plot includes all eight GPT runs and marks bigram as a single-value reference line.
- [x] Generated `samples.txt` from the best L checkpoint using the newline prompt, temperature 0.8, seeds 1-3, and 120 new tokens per sample.
- [x] Created `tools/facts.json` from run tables, logs, configs, tokenizer, validation text, speedup log, BUGLOG, and git history. Validation averages 2.3893065998329157 UTF-8 bytes per token; best GPT is L at 3.6752039575576783 versus bigram at 4.926096497412014.
- [x] Wrote `tools/report_text.md` and `tools/build_report.py`; built `report.pdf`. Programmatic checks confirm Muhammad Ali Tahirzadeh is the first text line, the main report is 3 pages, and the specification-notes appendix brings the PDF to 4 pages. Rendered and visually inspected all pages.
- [x] Completed the Azerbaijani defense guide with the Day 4 analysis, sample-generation, reporting, and A1-A5 explanations tied to the recorded runs.
- [x] Made three content commits after 04:00 Asia/Baku and pushed each one: `14423fe` (figures and samples, 04:00:19 +04), `d25d8f3` (report and facts, 04:00:52 +04), and `40689bb` (guide and BUGLOG fixes, 04:01:44 +04). This final progress/facts update is the fourth real Day 4 commit; all four commits are pushed to origin/main.
- [x] Day 4 work is complete and the finished report/facts now include the Day 4 BUGLOG entries and commit history through `40689bb`.

## Day 4 background runs
- None. The experiment queue is complete; no training or generation process remains active.

## Day 4 commit dates
- 2026-11-18: four real commits (three content commits above, plus this final progress update); all were pushed to origin/main.
- The history now contains commits on four distinct dates (Day 1 through Day 4); Day 5 remains necessary for the required fifth date.

## Day 5 progress (2026-11-19)
- [x] Session start: read AGENTS.md and PROGRESS.md, confirmed `main` was clean and up to date with `origin/main`, checked recent history and background processes, and verified GitHub CLI authentication.
- [x] Current test suite: 36 passed in 48.83 seconds. No training queue is active; all eight configured runs and the bigram baseline are already complete.
- [x] Rebuilt `report.pdf` from the current data. The builder verified the nine run rows, all eight config/log pairs, parameter formulas, and logged best/final losses. The PDF has 4 pages total, 3 main pages, and Muhammad Ali Tahirzadeh is the first text line; all pages were rendered and visually inspected.
- [x] Rechecked the report values and refreshed `tools/facts.json`, including commit history through the first Day 5 commit `e79db7e`.
- [x] Created `ai_disclosure.md` with one code-generation label for each PDF part A-F and only actions supported by the provided work history.
- [x] Added `tools/package.py` and `tools/make_email_text.py`; wrote `FINAL_STEPS.md` with the matching email text and Gmail compose link. Added explanations of the hand-off files to the defense guide.
- [x] Committed and pushed the source and hand-off files in `e79db7e` (2026-11-19 07:47:56 +04). The worktree was clean when `tools/package.py` ran; it passed with 31 commits on 5 dates and no short-history override.
- [x] Built `C:\Users\Hp\hw1\HW1_Muhammad_Ali_Tahirzadeh.zip`; extracted it under a temporary directory in `scratch/` and verified the exact top-level layout, 8 configs, 9 logs, and 28 files.
- [x] Created `C:\Users\Hp\hw1\HW1_Muhammad_Ali_Tahirzadeh_email.txt` after the package and extraction checks. Its email content matches `FINAL_STEPS.md`; no message was sent and no `.eml` was created.
- [x] Wrote `DEFINITION_OF_DONE.md` with evidence for all 15 required items. This final progress/DoD update is the second real Day 5 commit and is pushed with the rest of today's work.

## Day 5 background runs
- None. The experiment queue completed on Day 2 and no training or generation process is active.

## Day 5 commit dates
- 2026-11-19: two real commits, including this final progress/DoD update; both are pushed to origin/main.
- The repository now has commit activity on five distinct dates, Day 1 through Day 5.

## README polish (2026-11-19)
- [x] Replaced the starter README with a project overview, implementation summary, measured results, benchmark, setup/run commands, repository map, and embedded figures.
- [x] Cross-checked displayed run values against `runs.csv` and generation throughput against `logs/speedup_M.csv`.
- [x] `git diff --check` passed. This was a documentation-only update; no code or experiment outputs changed, and the test suite was not rerun.
- No training or other background process is active.
