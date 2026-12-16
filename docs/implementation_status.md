# Build ledger
Five work packages with acceptance gates in PROJECT_SPEC.md
1. Research, doctor, official trained checkpoint and measured output (0–1, in progress)
2. Architecture capabilities, state invariants, upstream parity and reconstructible traces (2–4, planned)
3. Budget enforcement, policy comparisons and split calibration (5–7, planned)
4. Projection parity, cache boundaries, batching and service lifecycle (8–11, planned)
5. Matched baselines, experiments, analysis, audit and reproducible release (12, planned)

## Phase 0 · Tested · PASS
Doctor and packaging in src, pyproject and CPU CI. Compared selected wheel to official PyTorch cu130 index, upstream dLLM dependencies and runtime arch list. CPU fallback test 1/1 passed. See results/hardware.json for actual SM120 matmuls, memory and SDPA probes. Forced flash backend unavailable, external kernels absent. Continue with SDPA. Linux CI pending. Windows lock reflects 3.13.
