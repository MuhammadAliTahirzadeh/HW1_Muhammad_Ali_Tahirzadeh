# HW1 — Build a GPT from Scratch

**Student:** Muhammad Ali Tahirzadeh

**Project:** Character-level language modeling with an original byte-level BPE tokenizer and a decoder-only GPT implemented in PyTorch.

This repository contains the implementation, experiment configurations and logs, generated samples, figures, and final report for the assignment. The model is trained and evaluated on Tiny Shakespeare using a character-based 90/10 train/validation split.

## Results

The table shows the best validation loss recorded for each completed run. Loss is in nats per token; parameter counts and losses are taken from [`runs.csv`](runs.csv), with GPT values traceable to the corresponding files in [`logs/`](logs/).

| Run | Configuration | Parameters | Best validation loss |
| --- | --- | ---: | ---: |
| Bigram | Add-one smoothed baseline | 1,048,576 | 4.9261 |
| S | 2 layers, 2 heads, width 64 | 172,672 | 4.2527 |
| M | 4 layers, 4 heads, width 128 | 936,192 | 3.7551 |
| L | 6 layers, 6 heads, width 192 | 2,880,384 | **3.6752** |
| A1 | M without position embeddings | 919,808 | 3.9222 |
| A2 | M with Post-LN blocks | 936,192 | 3.8090 |
| A3 | M with maximum learning rate 0.01 | 936,192 | 3.7548 |
| A4 | M with dropout 0.0 | 936,192 | 3.7817 |
| A5 | M with context length 64 | 928,000 | 3.8078 |

Run L achieved the lowest GPT validation loss, **3.6752**, which is **25.39% lower** than the bigram baseline. These results come from the recorded single-seed experiments and should not be read as a claim about performance across random seeds.

### Generation benchmark

On an NVIDIA GeForce RTX 3050 Laptop GPU, greedy generation with the M checkpoint measured **195.1 tokens/s** without the key/value cache and **218.8 tokens/s** with it, a **1.12×** speed-up. The recorded medians are in [`logs/speedup_M.csv`](logs/speedup_M.csv).

## Implementation

- **Tokenizer:** byte-level BPE over the full UTF-8 training text, with deterministic frequency-tie handling and no word or whitespace pre-splitting. The saved 1,024-token vocabulary is in [`tokenizer.json`](tokenizer.json).
- **Model:** learned token and position embeddings; manually computed causal self-attention; residual MLP blocks; final layer normalization; and tied token-embedding/output weights. Optional settings support the no-position and Post-LN ablations.
- **Training:** seeded random token windows, AdamW, separate weight-decay groups, manual global gradient clipping, and a warm-up/cosine learning-rate schedule. Validation loss is measured at the configured intervals and selects the saved best checkpoint.
- **Generation:** greedy or sampled autoregressive decoding, with temperature, top-k, top-p, and an optional per-layer key/value cache.
- **Baseline:** an add-one smoothed bigram model fitted on the training token IDs.

The tokenizer is fitted only on the first 90% of the source text by character count. The final 10% is reserved for validation and model selection. The source text is committed at [`data/input.txt`](data/input.txt).

## Reproduce

The checked-in `requirements.txt` targets the CUDA-enabled PyTorch build used for these experiments. On a Windows machine with a compatible NVIDIA driver, create the environment and install the listed dependencies with PowerShell:

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

To train one configuration:

```powershell
.venv\Scripts\python.exe train.py --config configs\M.json
```

To run the small pipeline smoke check (writes only under `scratch/`):

```powershell
.venv\Scripts\python.exe train.py --config configs\M.json --smoke
```

To launch the sequential experiment queue, which skips completed run IDs:

```powershell
.venv\Scripts\python.exe tools\run_all.py
```

Run the project tests with:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

The committed results were produced with Python 3.13.2, PyTorch 2.14.1+cu132, and an NVIDIA GeForce RTX 3050 Laptop GPU. Floating-point results and throughput can vary across hardware and software environments.

## Repository contents

| Path | Contents |
| --- | --- |
| [`tokenizer.py`](tokenizer.py), [`tokenizer.json`](tokenizer.json) | BPE tokenizer implementation and learned vocabulary |
| [`model.py`](model.py), [`generate.py`](generate.py) | GPT model and autoregressive generation |
| [`train.py`](train.py), [`bigram.py`](bigram.py) | Training pipeline and baseline |
| [`configs/`](configs/) | The S, M, L, and A1–A5 experiment settings |
| [`logs/`](logs/), [`runs.csv`](runs.csv) | Evaluation histories, benchmark, and aggregate run results |
| [`ckpt/`](ckpt/) | Best model-only checkpoints for completed runs |
| [`figures/`](figures/) | Validation-loss and model-size plots |
| [`samples.txt`](samples.txt) | Three samples from the best L checkpoint |
| [`report.pdf`](report.pdf) | Assignment report and specification notes |
| [`ai_disclosure.md`](ai_disclosure.md) | AI-use disclosure |
| [`tools/`](tools/) | Tests, report/figure/package utilities, and Azerbaijani code guide |

The submission ZIP is generated by `tools/package.py` and intentionally excludes the dataset, checkpoints, tools, figures, and project notes. See [`FINAL_STEPS.md`](FINAL_STEPS.md) for the hand-off checklist.

## Figures

Validation loss across the GPT runs, with the bigram baseline shown as a reference:

![Validation-loss curves for the completed runs](figures/validation_loss_curves.png)

Best validation loss by parameter count for S, M, and L:

![Model size and best validation loss](figures/size_vs_validation_loss.png)
