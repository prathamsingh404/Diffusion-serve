# Build ledger
Five work packages with acceptance gates in PROJECT_SPEC.md
1. Research, doctor, official trained checkpoint and measured output (0–1, in progress)
2. Architecture capabilities, state invariants, upstream parity and reconstructible traces (2–4, planned)
3. Budget enforcement, policy comparisons and split calibration (5–7, planned)
4. Projection parity, cache boundaries, batching and service lifecycle (8–11, planned)
5. Matched baselines, experiments, analysis, audit and reproducible release (12, planned)

## Phase 0 · Tested · PASS
Doctor and packaging in src, pyproject and CPU CI. Compared selected wheel to official PyTorch cu130 index, upstream dLLM dependencies and runtime arch list. CPU fallback test 1/1 passed. See results/hardware.json for actual SM120 matmuls, memory and SDPA probes. Forced flash backend unavailable, external kernels absent. Continue with SDPA. Linux CI pending. Windows lock reflects 3.13.
## Phase 1 · Tested · PASS for execution
scripts/reference.py loads the trained Coder MDLM using unmodified pinned dLLM Qwen2 and sampler modules, bypassing training imports. Shortened to 32 positions / 16 steps for initial smoke. Three CUDA calls completed, including one cold call. See results/reference-mdlm.json for input, output, every state, times and peaks. Two degenerate outputs and one fenced answer. 494,032,768 loaded parameters. No quality gate passed by implication. Inspect embedding tie before recommending deployment.
## Phase 2 · Tested · PASS for adapter contracts
models.py and configs/models use Transformers 4.57 Qwen2 explicit attention dictionary after reviewing installed forward and dLLM. CPU 3/3 including mask, registry and token failures. Untied diagnostic loads 630,167,424 parameters but did not repair the displayed output. Keep original tying. Full numerical gate follows.
Architecture review 0–2: retain a single reviewed checkpoint family and a CPU fixture. No reason to load training dependencies or assume all adaptations are equivalent. Matrix dates still current.
## Phase 3 · Tested MDLM · PASS
engine.py and tests/test_engine.py compare all steps in three MDLM histories. 12 passed with RUN_GPU=1 and BD3 deselected during a CDN failure. Exact match, immutable CPU suffix and cancellation passed. BD3 remains separately gated. Greedy only. Schedule follows dLLM samplers/utils.py, not the older card remainder rule.
## Phase 4 · Tested · PASS for trace integrity
telemetry.py and engine hooks use CUDA events and explicit diagnostic synchronization. 12 CPU tests passed including replay. Detailed traces retain sensitive IDs, use only on public inputs. Overhead measurement scheduled under E12.
## Phase 5 · Experimentally validated for measured shapes
memory.py, profile.py and tests/test_guard.py. 15 CPU tests passed, including injected OOM and concurrent reservations. 117 CUDA attempts, 105 completed, 12 conservatively rejected. See results/raw/memory/analysis.json. No physical OOM claim. The empirical envelope ties the analytical upper estimate, with high overprediction. Nearest neighbor underpredicts by up to 628,398,592 bytes. Unknown feasibility on rejected shapes.
Architecture review 3–5: preserve architecture masks, benchmark without detailed tracing. NVML readings are snapshots. Retain explicit headroom for allocator uncertainty. No change to hypotheses or reference identity.
## Phase 6 · Tested · PASS for software
policies.py uses stable float reductions and forced progress. Threshold and stability expand a scheduled minimum. CPU checks 22 passed including saturated logits and all MDLM modes. Compare real task scores in the pilot. BD3 is restricted to the documented 32 positions.
## Phase 7 · Tested · PASS for selection mechanics, quality target missed
quality.py and bench.py. Split integrity, frontier and rejection tests passed. Pilot used 84 calibration and 84 held-out runs. None of seven settings solved any of four test prompts exactly. The calibrated QA choice failed to generalize. Reference fallback also failed JSON. See raw/pilot, no per-request guarantee.
## Phase 8 · Tested
projection.py applies the actual final head, float32 reductions and gather/scatter. 29 CPU tests passed including half and BF16. Numerical and integrated GPU comparison follows.
## Phase 9 · Implemented
cache.py scopes state to one active block and copies prior KV before mutation per dLLM. CPU suite 30 passed. Exact trained block parity still blocked by download failure. Test approximate MDLM cache separately.
## Checkpoint recovery and cache review
The pinned BD3 weights and Coder AR control both recovered after repeated CDN failures. First GPU parity run failed at step 6 with a full uncached BD3 pass. Reviewed dLLM prefix construction and selected its exact per-block KV path by default. Both architectures now match all three upstream 16-step histories (36 tests passed including GPU). The uncached variant remains an explicit experimental choice. Native MDLM infill and a two-row batch matched independently. See results/checks.json. Full 128-step reference artifact includes extra resident validation tensors, so do not compare that peak with standalone runs.
Architecture review 6–8: stable reductions may increase peak, and argmax parity alone cannot certify a trajectory. Keep all projection modes opt-in. See results/raw/ablation. The pilot remains too small for statistical claims.
