# Adapter contracts
The two pinned Coder configs use Qwen2 layers and same-site prediction. Transformers 4.57.0 accepts an explicit full_attention map in its backbone. That bypasses the default causal path. The language head consumes final normalized states. Loading uses local safetensors and no repository Python. Keep the mask, EOS and pad distinct.

MDLM keeps an EOS-filled right margin with additive padding masks. Each row owns an editable range. An optional suffix is immutable. A block is a selection window. BD3 rounds the longest prompt up to 32, pads on the left, counts non-padding positions for RoPE and allows keys only from current or earlier physical blocks. Each finished prefix is recomputed before sampling the next block. Uncached evaluation can shift BF16 rankings.

To add a family, first freeze an independent oracle and raw histories. Document mask semantics, validate IDs, inspect the true head and prove greedy transitions before enabling features. Never inherit infill or cache eligibility from the base AR name.
