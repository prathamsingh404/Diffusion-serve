# Build ledger
Five work packages with acceptance gates in PROJECT_SPEC.md
1. Research, doctor, official trained checkpoint and measured output (0–1, tested)
2. Architecture capabilities, state invariants, upstream parity and reconstructible traces (2–4, tested)
3. Budget enforcement, policy comparisons and split calibration (5–7, tested)
4. Projection parity, cache boundaries, batching and service lifecycle (8–11, tested)
5. Matched baselines, experiments, analysis, audit and reproducible release (12, tested)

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
## Phase 9 · Tested after recovery
cache.py scopes state to one active block and copies prior KV before mutation per dLLM. CPU suite 30 passed. Exact trained block parity still blocked by download failure. Test approximate MDLM cache separately.
## Checkpoint recovery and cache review
The pinned BD3 weights and Coder AR control both recovered after repeated CDN failures. First GPU parity run failed at step 6 with a full uncached BD3 pass. Reviewed dLLM prefix construction and selected its exact per-block KV path by default. Both architectures now match all three upstream 16-step histories (36 tests passed including GPU). The uncached variant remains an explicit experimental choice. Native MDLM infill and a two-row batch matched independently. See results/checks.json. Full 128-step reference artifact includes extra resident validation tensors, so do not compare that peak with standalone runs.
Architecture review 6–8: stable reductions may increase peak, and argmax parity alone cannot certify a trajectory. Keep all projection modes opt-in. See results/raw/ablation. The pilot remains too small for statistical claims.

## Phase 10 · Tested · PASS for bounded scheduling
scheduler.py, tests/test_scheduler.py, scripts/queue_bench.py. Three focused tests passed. Thirty real CUDA trials with 240 arrivals, 238 completed. Two FIFO timeouts. All failed the exact single-number criterion. Queue throughput is an operational metric only. An audit found redundant tokenization and one early EOS row could inherit unresolved future masks from a longer batch peer. Fixed both and added a mixed-EOS regression. Historical timings precede those corrections.
## Phase 11 · Tested · PASS for localhost
service.py, cli.py and scripts/http_smoke.py. ASGI tests plus a real Uvicorn socket with the trained MDLM served model inspection, auto policy generation, infilling and cancellation. See results/http.json. Do not expose publicly. Startup exceptions use CLI errors. Cooperative shutdown and deadlines are best effort.
Architecture review 9–11: private cache lifetime and one owner per GPU retained. No mid-step joining. Preserve explicit flags for experimental MDLM cache. Sixteen-step reference parity now covers both models. The longer BD3 case also matched 12 successive states.
## Phase 12 · Tested · PASS for exploratory evidence
bench.py, report.py, scripts/code_eval.py, scripts/reader.py, results and research/technical_report.md. 46 tests passed including both GPU histories, 44 passed in the CPU-compatible selection. One TestClient deprecation warning. Ruff clean. Focused mypy checks passed on state, scheduler and quality with imported modules skipped. The separate upstream regression patch passes when executed using the pinned source modules. Its original test filename triggered collection outside the source tree without dLLM. Renamed the standalone proposal and restricted local discovery to tests. No GPU test is filtered from the full suite.
A 500 million fuel limit failed the HumanEval/28 reference solution. All five controls and two candidate programs passed after raising the WASI fuel allowance to two billion for the entire final run. Results/raw/code holds the interrupted attempt and results/raw/code-final holds the repeat. See the report for exact values.
## Final audit
Primary 3.13 editable environment and separate 3.11 wheel install ran. The wheel executed doctor, CPU smoke, MDLM CUDA trace and replay. The hardware reports and JSONL are in results. No claim of Linux qualification. Code checks were repeated after the wheel smoke. Rebuild the wheel from this checkout before distributing. No package or upstream submission. Model weights, interpreter downloads, environment files and upstream clones stay local.
## Remaining work
This is an experimental release. H2 and the held-out target failed. No empirical admission improvement established. No verified Fast-dLLM adapter, direct commercial comparison, built-in structured repair retry, production tenant isolation, custom fused kernel or continuous batching. Wider task suites, workload-independent safety margins, formal noninferiority, direct energy and tail claims remain unverified. The next useful experiment is a larger prospective split with a meaningful nonzero baseline. See limitations.md and the technical report.
