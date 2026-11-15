# Assumptions and specification decisions

1. The PDF's claim that the optimized attention primitive is permitted is ignored. Attention will use explicit score computation, a causal mask, softmax, dropout, and value multiplication as required by the controlling specification.
2. BPE frequency ties use the lexicographically smallest `(a, b)` pair, not the pair appearing first in the text.
3. Training uses the configured `warmup_steps` (200 for the standard configs), not 137.
4. The attention class is named `CausalSelfAttention`; no mandated file header or silent change is added. The post-LN option preserves the final normalization so parameter counts remain equal to the reference M model.
5. The final 10% is called the validation split, not a “holdout shard”; the decisions will be disclosed in the report appendix.

Post-LN implements `LN(x + Attn(x))` followed by `LN(x + MLP(x))`, with the ordinary final output normalization retained, as specified.
