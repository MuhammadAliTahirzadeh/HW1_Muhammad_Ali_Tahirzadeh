Muhammad Ali Tahirzadeh
# HW1 - Build a GPT from Scratch

I implemented a byte-level tokenizer, a decoder-only GPT, a training pipeline, and autoregressive generation. I trained the specified model sizes and ablations on Tiny Shakespeare, then compared their validation losses with an add-one bigram baseline. Results and examples below are taken from the checked-in run logs and generated samples.

## Method

The tokenizer learns byte merges from the training portion of the character-based split. The model uses learned token and position embeddings, manual causal attention, residual blocks, and tied input/output weights. Training uses seeded random windows, AdamW, manual gradient clipping, and the configured warmup/cosine learning-rate schedule. Each validation point is the mean over the fixed validation batches recorded for that run.

## Results

The table reports the completed runs. Parameter counts and losses come from runs.csv; each GPT loss is traceable to its run log. The bigram baseline is included for comparison.

[[RESULTS_TABLE]]

The best GPT result was run {best_run}: validation loss {best_loss:.4f}, {improvement_pct:.2f}% below the bigram loss {bigram_loss:.4f}. The model-size plot compares only S, M, and L.

[[SPEEDUP_TABLE]]

[[FIGURES_START]]
## Figures

Figure 1 shows validation loss over the recorded evaluation steps. The dashed bigram line is a single measured validation value, not a training curve.

[[FIGURE_CURVES]]

Figure 2 compares the best validation loss for S, M, and L; the horizontal axis uses a logarithmic scale.

[[FIGURE_SIZE]]

[[ANSWERS_START]]
## Answers

R1 - The real issue I chose as the most time-consuming was the Windows detached-queue PID mismatch. The launcher recorded a PID different from the worker, and the original process check did not reliably identify the live child. I found it by inspecting the process tree, then changed the worker to record its own PID and used Windows process handles for liveness checks (BUGLOG.md; fix commit {r1_commit}).

R2 - I found the near tie between the high-learning-rate run A3 and reference run M most surprising. A3 used a {lr_ratio:.0f}-fold larger maximum learning rate, yet its best validation loss was {a3_loss:.6f} at step {a3_step}, versus {m_loss:.6f} for M at step {m_step}; A3 finished with finite losses. I expected a more visible difference. The gap is only {a3_gap:.6f}, so this single-seed result does not show that the larger rate is generally better (runs A3 and M, their best-loss log rows).

R3 - Among the fixed M ablations A1-A5, removing position embeddings had the largest validation-loss increase: M was {m_loss:.4f}, while A1 was {a1_loss:.4f}, a difference of {a1_delta:.4f} (runs M and A1). This is the largest change among those single-factor comparisons.

R4 - Across all {sample_count} run L samples, the text often imitates Shakespearean dialogue and speaker labels but forms malformed words and broken clauses. Examples include "shortlers" and "arriage" in one sample, "breckle" and "crove" in another, and "acceeming" and "repliction" in a third. The tokenizer merges the full byte stream without word-boundary pre-splitting, so the small model can assemble plausible-looking fragments without reliably preserving word meaning. These are the actual outputs from samples.txt using the L checkpoint selected at log step {l_best_step}; this is an interpretation of one set of samples, not a general causal claim.

R5 - The first {merge_count} learned merges, shown as Python byte-string representations, are: {first_merges}. They are frequent adjacent byte sequences in the training text; because the algorithm does not split on whitespace, a merge can include a space or only part of a word. On the validation text, the tokenizer averages {bytes_per_token:.4f} UTF-8 bytes per token.

[[APPENDIX_START]]
## Appendix: Specification notes

Decision 1: I ignored the PDF clarification permitting its optimized attention primitive, because the controlling section forbids it. I implemented attention with explicit scores, a causal mask, softmax, dropout, and multiplication by values.

Decision 2: For BPE frequency ties, I used the smallest first token ID and then the smallest second token ID, not first occurrence in the text.

Decision 3: Training used the warm-up value in each configuration, not the conflicting fixed-step instruction in the PDF.

Decision 4: I used CausalSelfAttention, not the requested CausalSelfAttentionK name. I did not add the requested file header or apply a silent change. Post-LN retains the final normalization so its parameter count matches M.

Decision 5: The report calls the final split validation, not the alternate "holdout shard" name suggested in the PDF.
