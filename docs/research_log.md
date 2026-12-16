# Investigation, 2026-12-16
Started from the Tiny-A2D collection and dLLM inference examples. See research/ for sources.
## Source inspection
All on 2026-12-16, Apache-2.0 repositories
- [dLLM](https://github.com/ZHZisZZ/dllm/tree/ca176752fbceec49c6b4777a2c18ae88e4eb10ed) examples/a2d, dllm/utils/models.py, pipelines/a2d/models/qwen2, core/samplers and schedulers. Use reference modules directly for validation. Mask ID 151665, thinking disabled. MDLM right-pads with EOS, BD3 left-aligns block boundaries via left padding and clones prefix KV per pass.
- [Fast-dLLM](https://github.com/NVlabs/Fast-dLLM/tree/a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b) v1/llada/generate.py prefix refresh and threshold variants.
- [dInfer](https://github.com/inclusionAI/dInfer/tree/1ffeb961cd258bede74fcf5ca8a416ae6d57b18f) python/dinfer/decoding/generate_cache.py fixed modulo update, explicit position replacement. Neither external cache API is assumed compatible.
- Screened arXiv HTML, ICML proceedings and ACL Anthology. Venue and organization search was targeted, not exhaustive. No local vLLM or SGLang validation.
Final review covered the PyTorch memory management notes, dLLM sampling tests and GitHub issue 10 and PR 53. Added local conservation test for ragged rows. VMware Labs CPython WASI and Wasmtime provide a separate code execution boundary. No host evaluation of generated Python.
