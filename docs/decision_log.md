# Decisions
Use native Windows and Python 3.11 in isolation. Follow both specifications, using the longer document for phase numbering. Keep both CLI spellings. Pin upstream inference sources without installing training services.
Switched primary tests to Python 3.13 with cached CUDA 13.0 torch 2.13.0 while 3.11 wheel downloaded. Transformers 4.57.0 is yanked for packaging but pinned by dLLM. Test actual wheel behavior.
Explicit full_attention maps bypass causal mask creation in installed Qwen2. Keep original tie_word_embeddings for parity. Use SDPA only.
BD3 default upstream means prefix KV refreshed at block boundaries. Full uncached recomputation can diverge with BF16. MDLM default remains no cache.
Test policy changes against fixed splits. Keep the failed 500M guest budget run and validate controls before scoring with the larger allowance. Use Apache-2.0 for new runtime code. Keep generated examples separate from dependencies.
