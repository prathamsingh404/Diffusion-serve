MASTER ENGINEERING SPECIFICATION
DiffusionServe — Memory-Budgeted and Quality-Calibrated Diffusion Language Model Runtime
0. Your role and responsibilities
Act as a principal ML systems engineer, GPU performance engineer, research engineer, inference-runtime architect and scientific software developer.

You are responsible for researching, designing, implementing, testing, benchmarking, documenting and progressively improving an open-source inference runtime named DiffusionServe.

This is a serious frontier AI infrastructure project, not a college demonstration, chatbot application, generic research-paper reproduction or frontend-oriented AI project.

The repository should demonstrate engineering capabilities relevant to teams working on advanced language model architectures, inference optimization, GPU systems, AI compilers and production model serving.

The project must prioritize correctness, reproducibility, maintainability, measurable engineering utility and scientific integrity over feature count.

Do not manufacture novelty, benchmark results, experimental improvements or research conclusions.

The central objective is to build a practical runtime around established breakthroughs in diffusion language modeling, concentrating on deployment under constrained GPU memory, quality-calibrated acceleration and diffusion-specific execution profiling.

1. Project identity
Repository name:

diffusion-serve

Python package name:

diffusionserve

CLI command:

diffserve

Project title:

DiffusionServe: A Memory-Budgeted and Quality-Calibrated Runtime for Diffusion Language Models

Short description:

An experimental inference runtime and reproducible evaluation toolkit for diffusion language models, optimized for memory-constrained consumer GPUs.

Primary project categories:
- ML systems engineering
- Diffusion language models
- GPU inference optimization
- Memory management
- Model serving
- Scientific benchmarking
- Hardware-aware AI infrastructure
The project must not claim to be the first diffusion language model runtime.

Existing systems already include dInfer, dLLM-Serve, SGLang diffusion support, native diffusion integrations in vLLM and research implementations of Fast-dLLM.

Our contribution is a focused, independently testable implementation of compatible techniques and a systematic investigation of their behavior on accessible consumer hardware.

2. Hardware and environmental constraints
Primary development machine:
- HP Victus laptop
- AMD Ryzen 7 260 processor
- NVIDIA RTX 5050 Laptop GPU
- 8 GB nominal VRAM
- Approximately 80 W GPU power limit
- 24 GB DDR5 system memory
- Windows 11
- WSL2 Ubuntu available or installable if required
These are the expected specifications. Detect the actual environment rather than hardcoding these assumptions.

Before implementing CUDA functionality:
1. Inspect the operating system.
2. Detect the NVIDIA driver.
3. Run nvidia-smi.
4. Identify the GPU architecture and compute capability.
5. Inspect installed Python versions.
6. Inspect installed CUDA-compatible PyTorch builds.
7. Verify that PyTorch supports the detected GPU architecture.
8. Execute a small CUDA tensor operation.
9. Verify FP16 and BF16 support.
10. Check available system memory.
11. Inspect available disk space.
12. Measure baseline GPU memory occupation.
13. Detect relevant CUDA toolkit and compiler availability.
14. Check whether Triton and optional acceleration libraries are compatible.
15. Produce a machine-readable hardware capability report.
Do not assume the CUDA version displayed by nvidia-smi is the installed CUDA toolkit version.

Distinguish:
- NVIDIA driver compatibility
- PyTorch CUDA runtime version
- Installed CUDA toolkit
- GPU compute capability
- Compiled architecture support
- Available versus total VRAM
Prefer native Windows for initial PyTorch experimentation if it works reliably. Use WSL2 or Linux for components that have verified Linux-specific dependencies.

Do not require Docker, Kubernetes or a distributed cluster for the first release.

Do not install unnecessary frameworks.

Do not uninstall existing software or make destructive system changes.

Create an isolated Python environment.

The environment must remain usable without a GPU for lightweight unit tests and synthetic runtime validation.

3. Mandatory autonomous engineering workflow
This section applies throughout the entire project.

Do not implement the project as one enormous unreviewed code-generation operation.

Work through explicit phases with validation gates.

Before each major phase:
1. Re-read this specification.
2. Read relevant existing project files.
3. Inspect current tests and experiment results.
4. Identify assumptions inherited from previous phases.
5. Research relevant papers and official implementations.
6. Verify dependency APIs against their actual documentation and source code.
7. Check whether a planned feature already exists in an upstream library.
8. Determine whether integration, adaptation or independent implementation is appropriate.
9. Write a concise implementation plan.
10. Identify failure modes and acceptance criteria.
After each major phase:
1. Review the newly written code.
2. Run relevant unit tests.
3. Run integration tests.
4. Compare behavior against reference implementations.
5. Check numerical correctness.
6. Inspect memory usage where relevant.
7. Examine error handling.
8. Remove unnecessary abstractions.
9. Update documentation.
10. Update the implementation progress file.
11. Record actual results and unresolved problems.
12. Decide whether the next phase is ready.
Create these persistent files:
- AGENTS.md
- PROJECT_SPEC.md
- docs/implementation_status.md
- docs/research_log.md
- docs/decision_log.md
- docs/limitations.md
- docs/experiment_registry.md
Store this specification in PROJECT_SPEC.md.

The project instructions in AGENTS.md must require future Codex sessions to read PROJECT_SPEC.md, implementation status, research log and decision log before modifying important subsystems.

Every major implementation phase must have a status:
- Planned
- In progress
- Implemented
- Tested
- Experimentally validated
- Blocked
- Deferred
Do not mark a feature experimentally validated merely because unit tests pass.

Do not bypass failed tests to continue development.

If a feature is blocked by unavailable hardware, inaccessible model weights, incompatible dependencies or unsupported APIs, record the blocker and implement a justified alternative only when scientifically appropriate.

If internet access is unavailable, record that literature verification was blocked. Do not invent references.

Use real, concise Git commit messages when committing completed work. Do not fabricate development history.

4. Mandatory research phase
Before implementing the inference engine, investigate the following sources.
4.1 Mathematical foundations
Study:
1. Denoising Diffusion Probabilistic Models.
2. Structured Denoising Diffusion Models in Discrete State-Spaces — D3PM.
3. Score Entropy Discrete Diffusion — SEDD.
4. Simple and Effective Masked Diffusion Language Models — MDLM.
   https://arxiv.org/abs/2406.07524
   https://github.com/kuleshov-group/mdlm
5. Block Diffusion — BD3-LM.
6. Large Language Diffusion Models — LLaDA.
7. Dream diffusion language models.
8. Autoregressive-to-diffusion model adaptation techniques.
9. Masked language modeling and bidirectional attention.
10. Discrete diffusion sampling and absorbing-state masking.
Understand and document:
- Forward corruption processes.
- Reverse denoising processes.
- Mask tokens.
- Discrete token distributions.
- Denoising schedules.
- Absorbing-state diffusion.
- Token confidence.
- Remasking versus permanent commitment.
- Blockwise generation.
- Bidirectional versus causal attention.
- Diffusion model training objectives.
- Fixed-length generation limitations.
- Variable-length generation strategies.
- EOS handling.
- Differences between masked diffusion, block diffusion and edit-based diffusion.
Do not assume all diffusion architectures follow identical sampling rules.
4.2 Existing inference implementations
Study:
- dLLM: https://github.com/ZHZisZZ/dllm
- Tiny-A2D: https://huggingface.co/collections/dllm-hub/tiny-a2d
- Fast-dLLM: https://github.com/NVlabs/Fast-dLLM
- Fast-dLLM v2: https://arxiv.org/abs/2509.26328
- dInfer: https://github.com/inclusionAI/dInfer
- dInfer paper: https://arxiv.org/abs/2510.08666
- dLLM-Serve: https://arxiv.org/abs/2512.17077
- DiLaServe: https://arxiv.org/abs/2606.29094
- SGLang diffusion language model support.
- vLLM DiffusionGemma integration.
- Relevant Hugging Face model implementations.
Inspect actual source code, not only repository READMEs.

Locate the relevant implementations of:
- Model forward passes.
- Tokenizer configuration.
- Attention masks.
- Denoising loops.
- Block scheduling.
- Confidence scoring.
- Remasking.
- Cache allocation.
- Cache refresh.
- Batched sampling.
- Output extraction.
- EOS termination.
- Benchmark timing.
Record repository URLs, commit hashes, license information and the date each implementation was inspected.
4.3 Acceleration research
Study:
- Reliable Parallel Decoding:
  https://arxiv.org/abs/2609.36452
- Candidate-Aware Decoding:
  https://arxiv.org/abs/2607.28166
- Temporal-Spatial Parallel Decoding and Confidence Extrapolation:
  https://arxiv.org/abs/2605.30753
Investigate additional recent research concerning:
- Adaptive denoising.
- Confidence calibration.
- Entropy-based decoding.
- Prediction stability.
- Early termination.
- Cache invalidation.
- Logits-memory optimization.
- Diffusion request scheduling.
- Quality-aware service-level objectives.
- Consumer GPU deployment.
- Quantization compatibility.
Search Chinese AI research organizations including ByteDance Seed, Inclusion AI, Ant Group and relevant academic laboratories.

Search arXiv, OpenReview, ACL Anthology, MLSys, NeurIPS, ICML, ICLR, ASPLOS and OSDI.

Search official repositories, model cards and issue trackers.

Begin with a targeted bibliography of approximately 20–30 relevant papers and technical resources. Prioritize reading the most relevant primary papers thoroughly rather than accumulating superficial citations.
4.4 Research deliverables
Create:
- research/literature_review.md
- research/references.bib
- research/prior_art_matrix.csv
- research/model_compatibility.md
- research/engineering_gap.md
The prior-art matrix must contain:
- Research title
- Authors or organization
- Publication date
- Source URL
- Architecture
- Supported models
- Hardware used
- Acceleration method
- Memory-management method
- Quality-evaluation methodology
- Available implementation
- License
- Relevant limitations
- Overlap with DiffusionServe
- Planned use in DiffusionServe
Do not describe an engineering gap as novel unless the evidence supports that claim.

Clearly distinguish confirmed prior work, proposed contributions and unresolved research questions.

5. Scientific objectives and hypotheses
Define the following hypotheses before conducting optimization experiments.

H1: Empirical GPU memory prediction combined with conservative admission control can reduce avoidable allocation failures.

H2: Workload-calibrated decoding policies can reduce response completion latency while remaining within predefined task-quality tolerances.

H3: Selective or chunked vocabulary projection and confidence processing can reduce peak intermediate memory usage for compatible model architectures.

H4: Memory-aware batching can improve completed-request throughput while maintaining acceptable tail latency.

H5: Diffusion inference may offer advantages over autoregressive inference in specific workload categories rather than universally.

H6: Approximate cache reuse may create measurable quality degradation under certain decoding conditions.

H7: A decoding policy calibrated on one model, task or sequence-length distribution may not generalize to another.

Define null hypotheses and evaluation criteria.

For every hypothesis:
- Specify the baseline.
- Specify the independent variables.
- Specify the dependent variables.
- Define the measurement procedure.
- Identify confounding variables.
- Define the quality tolerance.
- Record required sample sizes or exploratory limitations.
- Preserve negative results.
Do not change success criteria after observing the final test results without explicitly documenting the change.

Do not optimize against a held-out test set.

6. Technology stack
Core:
- Python
- PyTorch
- CUDA through PyTorch
- Hugging Face Transformers where compatible
- dLLM reference integrations
- Safetensors
- NumPy
- Pydantic or carefully designed dataclasses
- Typer or argparse
- PyYAML
Testing:
- pytest
- Hypothesis for suitable property-based tests
- Ruff
- Static type checking where practical
Benchmarking:
- CUDA events
- Python monotonic high-resolution clocks
- PyTorch Profiler
- PyTorch CUDA allocator statistics
- NVIDIA Management Library through a compatible Python binding
- Pandas
- Matplotlib
Serving, after the core is stable:
- FastAPI
- Uvicorn
- Asyncio
Optional optimization:
- Triton
- C++/CUDA extensions
- Torch compilation
- Supported quantization backends
Use optional dependency groups.

Do not make optional GPU optimization libraries mandatory for installing the core package.

Avoid adding Redis, PostgreSQL, React, Next.js or other infrastructure without a demonstrated requirement.

The core runtime must remain understandable and inspectable.

7. Repository structure
Create an organized repository similar to:
diffusion-serve/
├── AGENTS.md
├── PROJECT_SPEC.md
├── README.md
├── LICENSE
├── CITATION.cff
├── CHANGELOG.md
├── pyproject.toml
├── .gitignore
├── configs/
│   ├── models/
│   ├── policies/
│   ├── workloads/
│   └── experiments/
├── src/
│   └── diffusionserve/
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       ├── types.py
│       ├── errors.py
│       ├── models/
│       │   ├── base.py
│       │   ├── registry.py
│       │   ├── capabilities.py
│       │   ├── mdlm.py
│       │   ├── bd3lm.py
│       │   └── autoregressive.py
│       ├── engine/
│       │   ├── runtime.py
│       │   ├── request.py
│       │   ├── state.py
│       │   ├── sampler.py
│       │   └── termination.py
│       ├── decoding/
│       │   ├── schedules.py
│       │   ├── confidence.py
│       │   ├── commitment.py
│       │   ├── stability.py
│       │   └── length_policy.py
│       ├── memory/
│       │   ├── monitor.py
│       │   ├── profiler.py
│       │   ├── estimator.py
│       │   ├── admission.py
│       │   └── recovery.py
│       ├── quality/
│       │   ├── calibration.py
│       │   ├── policy.py
│       │   └── validators.py
│       ├── scheduling/
│       │   ├── queue.py
│       │   ├── scheduler.py
│       │   └── batching.py
│       ├── cache/
│       ├── telemetry/
│       ├── evaluation/
│       ├── kernels/
│       └── serving/
├── research/
├── baselines/
├── benchmarks/
├── experiments/
├── results/
│   ├── raw/
│   ├── processed/
│   └── figures/
├── examples/
├── scripts/
├── tests/
└── docs/
This is a proposed structure, not a requirement to create dozens of empty files.

Create modules when meaningful functionality is implemented.

Prefer cohesive modules over unnecessary abstraction.

Do not implement a dependency-injection framework or complex plugin system before the basic engine works.

8. Phase 0 — Environment and repository initialization
Implement a hardware inspection command:
diffserve doctor
It should report:
- Operating system
- Python version
- PyTorch version
- CUDA availability
- CUDA runtime version
- GPU model
- Compute capability
- Total VRAM
- Currently available VRAM
- System RAM
- Supported tensor precisions
- Optional dependency availability
- Relevant driver information
- Disk availability
Export the report as JSON.

Create a reproducible installation procedure.

Pin tested dependencies or provide a lockfile.

Record separate compatibility information for Windows and Linux.

Perform a GPU sanity test.

Ensure package imports work without downloading model weights.

Create a CI workflow for CPU-compatible tests.

GPU tests should be separately marked and should not pretend to run on CPU-only hosted runners.

Phase acceptance:
- Package installs.
- CLI executes.
- CPU tests pass.
- Hardware detection works.
- GPU capability checks are documented.
- No unnecessary model downloads have occurred.

9. Phase 1 — Reference model bring-up
Start with small publicly available models.

Primary candidates:
- dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1
- dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1
- dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-mdlm-v0.1
- dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-bd3lm-v0.1
Optional lightweight candidate:
- dllm-hub/ModernBERT-base-chat-v0.1
Verify that each identifier is still valid.

Inspect model cards, configuration files, weight formats and official sampling examples.

Do not infer actual parameter counts solely from model names.

Do not use untrained AR-to-diffusion conversion checkpoints as valid trained diffusion models.

Download only one primary checkpoint initially.

Prefer the official dLLM loading and sampling procedure.

Run the upstream inference example unchanged wherever possible.

Record:
- Exact model revision
- Tokenizer revision
- Model configuration
- Actual parameter count
- Precision
- Device
- Peak GPU memory
- Generation settings
- Input tokens
- Output tokens
- Seed
- Generated response
- Wall-clock latency
- Known limitations
Use at least several representative prompts.

Inspect whether the output is meaningful rather than considering a successful forward pass sufficient.

If the reference model produces poor results, document those results. Do not silently substitute outputs from another model.

Do not load unreviewed remote model code automatically. Inspect required custom code, pin revisions and document any necessary trust settings.

Phase acceptance:
- At least one real trained diffusion checkpoint executes successfully.
- A reference output artifact exists.
- Memory and timing are measured.
- Unsupported models are correctly documented.

10. Phase 2 — Model adapter architecture
Design a common model adapter interface.

The adapter must expose architecture-specific capabilities instead of pretending all diffusion models are interchangeable.

Suggested methods:
class DiffusionModelAdapter:
    def load(self, config): ...
    def capabilities(self): ...
    def tokenize(self, request): ...
    def initialize_state(self, request): ...
    def forward_step(self, state): ...
    def decode_step(self, state, logits, policy): ...
    def is_complete(self, state): ...
    def finalize(self, state): ...
    def release(self): ...
Adapt this interface after inspecting real upstream implementations.

Define model capability flags for:
- Full-sequence masked diffusion
- Block diffusion
- Native infilling
- Bidirectional attention
- Configurable denoising steps
- Configurable block sizes
- Cache support
- Exact historical block caching
- Approximate caching
- Variable-length generation
- Batched execution
- Intermediate hidden-state access
- Selective output projection
Create a model registry.

Allow configuration through YAML and CLI arguments.

Model configuration must include:
- Model ID
- Revision
- Architecture type
- Tokenizer
- Device
- Tensor precision
- Maximum supported context
- Mask token ID
- EOS token ID
- Padding token ID
- Attention behavior
- Default sampler
- Supported optimization features
Fail clearly when a requested feature is incompatible with a model.

Never silently use a causal attention mask for a bidirectional diffusion model.

Never implement diffusion behavior by simply wrapping an ordinary autoregressive generate() function.

Include a small deterministic synthetic adapter for testing runtime state transitions without real model weights.

Synthetic adapters are for software correctness testing only, not research performance conclusions.

11. Phase 3 — DiffusionCore execution engine
Implement a transparent denoising engine.

Begin with the model's verified reference sampling algorithm.

A conceptual absorbing-state masked diffusion process initializes the generation region with mask tokens and iteratively predicts token distributions at unresolved positions.

The actual implementation must follow the selected model's mathematical parameterization and attention semantics.

Represent each request with:
- Request ID
- Input prompt
- Tokenized prompt
- Initial generation mask
- Editable positions
- Immutable positions
- Generation length
- Step budget
- Current denoising step
- Current token state
- Position-level confidence information
- Block index where applicable
- Completion status
- Seed and random-generator state
- Timing information
- Error information
Implement an explicit state machine:
QUEUED
ADMITTED
INITIALIZED
DENOISING
VALIDATING
COMPLETED
FAILED
CANCELLED
REJECTED
Ensure that invalid state transitions are rejected.

Implement separate MDLM and BD3LM execution paths as necessary.

Preserve:
- Prompt tokens.
- Immutable infilling context.
- Model-specific attention masks.
- Correct position IDs.
- Block boundaries.
- Padding behavior.
- Randomness semantics.
- Special-token behavior.
Do not assume denoising always consists of permanently unmasking tokens. Some methods permit remasking or editing.

Implement a baseline fixed-step schedule.

Implement a verified reference low-confidence or confidence-based remasking policy only where the model supports it.

Allow deterministic sampling configurations.

Use per-request random generators where possible so request batching does not unnecessarily alter sampling behavior.

Define explicit handling for:
- Zero-length requests
- Invalid step counts
- Context overflow
- Unsupported generation lengths
- Empty input
- EOS handling
- Unresolved masks
- Nonfinite model outputs
- Cancellation
- Timeouts
- Allocation failures
Do not automatically truncate prompts or responses without an explicit policy and observable status.

Phase acceptance:
- Real model inference works through DiffusionServe.
- Outputs match the upstream deterministic reference where mathematically and numerically expected.
- Differences are investigated and documented.
- Prompt preservation tests pass.
- Mask and block invariants pass.
- No performance optimization is introduced before baseline correctness.

12. Phase 4 — DiffusionTrace observability engine
This is a core deliverable.

Ordinary LLM benchmarks are not sufficient for understanding diffusion inference.

Instrument each request at the following levels:
Request level
Record:
- Request ID
- Model revision
- Prompt length
- Requested generation length
- Actual output length
- Queue delay
- Tokenization latency
- Model execution latency
- Decoding overhead
- Validation latency
- Total wall-clock completion latency
- Peak allocated VRAM
- Peak reserved VRAM
- Number of denoising steps
- Number of model forward calls
- Termination reason
- Final status
Denoising-step level
Record:
- Step number
- Active block
- Active positions
- Masked positions before and after the step
- Number of newly committed positions
- Number of remasked positions
- Number of prediction changes
- Mean confidence
- Median confidence
- Selected confidence percentiles
- Forward-pass latency
- Confidence-processing latency
- Sampling latency
- Cache refresh activity
- Memory consumption
Optional position level
For debugging and selected experiments:
- Token position
- Predicted token ID
- Confidence
- Prediction stability
- Commitment step
- Remasking history
Position-level tracing must be optional because excessive instrumentation can distort benchmark performance and memory use.

Define tracing levels:
- Off
- Request
- Step
- Detailed
Use JSONL or another documented machine-readable format.

Separate performance benchmarking from high-overhead diagnostic tracing.

Measure instrumentation overhead.

Do not log raw prompts or generated private text by default in server mode.

Produce a terminal visualization of mask resolution across denoising steps.

For example:
Step 00  [MASK] [MASK] [MASK] [MASK]
Step 01  The    [MASK] [MASK] [MASK]
Step 02  The    future [MASK] parallel
Step 03  The    future is     parallel
Clearly distinguish provisional predictions from committed tokens.

Do not present intermediate diffusion predictions as final streaming outputs.

Implement trace replay for visualization and analysis, not as a substitute for real model inference.

13. Phase 5 — MemoryGuard
This subsystem is one of the primary project contributions.

The objective is to understand and control inference memory consumption within constrained environments.
13.1 Memory measurement
Measure separately:
- Model weight memory.
- Live allocated tensor memory.
- Reserved allocator memory.
- Peak allocated memory.
- Peak reserved memory.
- Device-level GPU memory usage.
- Available device memory.
- CPU process memory.
- Estimated activation memory.
- Estimated attention memory.
- Logits memory.
- Persistent cache memory.
- Temporary intermediate buffers.
Use supported PyTorch CUDA APIs.

Use NVML when available for device-level measurements.

Explain that PyTorch allocator statistics do not account for every GPU allocation made by external libraries or other processes.

Use synchronization correctly.

Do not report CPU dispatch duration as completed GPU execution time.

Avoid placing expensive synchronizations in the normal fast path unless necessary.
13.2 Analytical memory model
Implement an initial analytical model.

Weight memory is approximately:

parameter_count × bytes_per_parameter

Full dense logits memory is approximately:

batch_size × sequence_length × vocabulary_size × bytes_per_logit

For block-based models, inspect whether vocabulary projection actually occurs over the full sequence, active block or selected positions.

Account for:
- Padding
- Attention backend
- Activation dtype
- Model-specific temporary tensors
- Logits transformations
- FP32 probability conversion
- Cache allocation
- CUDA allocator behavior
The analytical model must be treated as an estimate, not an exact predictor.
13.3 Empirical memory profiling
Build a controlled profiling sweep.

Initial candidate sequence lengths:
- 128
- 256
- 512
- 1024
Initial generation lengths:
- 32
- 64
- 128
- 256
Initial batch sizes:
- 1
- 2
- 4
Only attempt larger workloads if safety checks indicate sufficient available memory.

Begin conservatively.

Use isolated subprocesses for potentially memory-intensive experiments.

Introduce timeouts and structured failure reporting.

Do not deliberately destabilize the entire operating system to test out-of-memory behavior.

Record all attempted configurations, including failures.
13.4 Memory prediction
Develop multiple estimator baselines:
1. Analytical estimator.
2. Nearest-profile lookup.
3. Conservative interpolation.
4. Lightweight regression model, if justified by collected data.
Possible features:
- Model revision
- Model parameter count
- Precision
- Batch size
- Prompt length
- Generation length
- Padded sequence length
- Block size
- Attention backend
- Cache mode
- Output projection strategy
Evaluate prediction quality using:
- Mean absolute error
- Relative error
- Worst-case underprediction
- High-percentile underprediction
- False-safe prediction rate
- False-rejection rate
Use held-out workload configurations.

Do not extrapolate confidently outside the measured region.

Use conservative safety margins derived from observed errors.
13.5 Admission control
Before admitting a request:
1. Determine the current memory budget.
2. Determine model residency.
3. Estimate incremental request memory.
4. Account for existing in-flight workloads.
5. Account for reserved but potentially reusable memory without double-counting it.
6. Apply a configurable safety margin.
7. Admit, queue or reject the request.
Support configurable budgets such as 4, 6 and 7 GiB for constrained-memory experiments.

These are software-defined budgets, not claims that the actual GPU has those capacities.

Account for display usage, background GPU applications and driver overhead.

The memory controller must not claim to guarantee prevention of all OOM failures.

External allocations and unmodeled transient peaks may still cause failures.
13.6 Recovery behavior
When an allocation error occurs:
- Record the error.
- Release request-owned references where safe.
- Identify the affected batch.
- Release unused cached allocator memory only where appropriate.
- Retry only with a bounded, explicitly defined fallback.
- Reduce batch size when permitted.
- Preserve requested quality semantics.
- Reject a request if it cannot be executed safely.
Do not silently reduce output length, precision or decoding quality.

Do not retry indefinitely.

Distinguish recoverable allocator failures from errors requiring worker restart.

If the CUDA process is no longer healthy, terminate and restart the isolated worker where implemented.
13.7 MemoryGuard evaluation
Compare:
- No admission control.
- Fixed heuristic limits.
- Analytical prediction.
- Empirical conservative prediction.
Measure:
- Attempted requests
- Completed requests
- Rejected requests
- Deferred requests
- Allocation failures
- False rejections
- Memory utilization
- Prediction error
- Recovery cost
- Throughput
A controller that avoids OOM by rejecting every request is not a successful controller.

Report the trade-off between reliability and workload acceptance.

14. Phase 6 — Decoding policy laboratory
Implement decoding strategies incrementally.

The objective is not to invent a new diffusion sampling algorithm unnecessarily. It is to evaluate and integrate compatible established techniques.
Policy A: Official reference sampler
Use the upstream model's recommended inference configuration.

This is the quality and correctness baseline.
Policy B: Fixed transfer schedule
Commit or update a predetermined number of eligible positions per step, when compatible with the model.
Policy C: Confidence ranking
Rank eligible positions by the confidence of the selected prediction.

For deterministic argmax prediction, the maximum softmax probability can be computed from the selected logit and log-sum-exp of the vocabulary logits.

Implement numerically stable computation.

Do not equate confidence with correctness.
Policy D: Confidence-threshold decoding
Permit parallel commitment of eligible positions above a configurable confidence threshold.

Include a bounded progress mechanism where the model permits it.

If progress cannot be made within the step budget, return an explicit incomplete status rather than pretending generation finished.
Policy E: Prediction stability
Track whether position-level predictions remain stable across successive denoising steps.

Investigate combining stability and confidence.

Record the added computational cost.
Policy F: Entropy-aware decoding
Measure uncertainty using the model's token distribution.

Investigate entropy-based candidate selection only after confirming compatibility.

Do not introduce undocumented sampling biases.
Policy G: Block-adaptive decoding
For compatible block diffusion models, evaluate:
- Block size
- Steps per block
- Confidence thresholds
- Block completion rules
- Cache compatibility
Do not apply block sizes or attention patterns unsupported by the model.
Policy H: Adaptive termination
Investigate early termination based on valid completion conditions.

A fully unmasked sequence is not necessarily semantically correct.

A sequence containing an EOS token is not necessarily safely complete when unresolved earlier positions remain.

Use architecture-specific termination semantics.

For structured tasks, validators may contribute to termination decisions, but the evaluation must account for any resulting task-specific bias.
Policy comparison
Evaluate policies over identical workload sets and model revisions.

Record:
- Model forward calls
- Denoising steps
- Tokens committed per forward pass
- Prediction revisions
- Latency
- Output correctness
- Incomplete generation rate
- Memory consumption
A policy that is faster only because it generates fewer meaningful output tokens must not be described as a general speed improvement.

15. Phase 7 — QualityController
This subsystem must use empirical calibration rather than relying on arbitrary confidence thresholds.

The goal is to select an inference configuration that satisfies an estimated task-quality constraint while minimizing latency and staying within a memory budget.
15.1 Define the configuration space
Potential parameters:
- Number of denoising steps
- Confidence threshold
- Stability window
- Block size
- Output-length policy
- Cache refresh interval
- Supported precision
- Batch strategy
Restrict configurations to model-supported combinations.
15.2 Calibration data
Construct separate:
- Development data
- Calibration data
- Held-out evaluation data
Prevent duplicate or substantially overlapping examples across splits.

Record dataset versions, split selection and seeds.

Task classes may include:
- Basic question answering
- Code generation
- Code infilling
- Structured JSON generation
- Text completion
Only include a workload if the model has verified support.
15.3 Offline policy profiling
Run a manageable configuration grid.

Start with a small pilot.

For each configuration, measure:
- Task-quality score
- Latency
- Memory consumption
- Completion rate
- Output length
- Failure rate
Construct a quality-latency-memory Pareto frontier.

Do not assume every workload requires the same decoding configuration.
15.4 Policy selection
Represent the conceptual optimization as:
minimize estimated latency(configuration, workload)

subject to:

estimated task quality >= required quality
estimated peak memory <= memory budget
configuration is supported by the model
Use calibrated empirical estimates.

Where enough data exists, incorporate uncertainty and conservative lower quality bounds.

If insufficient calibration evidence exists, use the verified reference policy.

If no compatible configuration meets the constraints, return an explicit unsatisfied-constraints result.

Do not falsely guarantee per-request semantic quality.

Quality targets apply to measured workload distributions unless a deterministic verifier establishes a specific output property.
15.5 Request features
Initially use interpretable workload features:
- Model family
- Task category supplied by the caller
- Prompt length
- Requested output length
- Context length
- Available VRAM
Do not train a complicated classifier before demonstrating that simple policy lookup is insufficient.

An optional task classifier may be introduced later and must have its own evaluation.
15.6 Fallback
Implement documented fallback strategies:
- Conservative decoding.
- Additional denoising where mathematically supported.
- Restart using reference settings when required.
- Structured-output validation.
- Clear failure reporting.
Account for the entire latency and computational cost of retries.

Do not report only the fastest successful attempt.
15.7 QualityController evaluation
Compare:
- Fixed reference policy
- Globally tuned policy
- Task-specific calibrated policy
- Conservative constraint-aware policy
- Oracle selection for retrospective analysis, clearly labeled as unavailable during real inference
Measure:
- Accuracy
- Functional correctness
- Valid output rate
- Latency
- Memory
- Quality-constraint violations
- Fallback frequency
- Generalization across workload groups
Use held-out data for final conclusions.

16. Phase 8 — Memory-efficient logits processing
This is a particularly important low-level engineering extension.

A language model may create a dense vocabulary-logits tensor even when the decoding policy requires predictions at only a subset of token positions.

Investigate whether unnecessary vocabulary projection or probability materialization can be avoided.
Experiment 1: Reference dense logits
Measure the existing model's full output-projection path.

Determine which tensors dominate peak memory.
Experiment 2: Avoid full probability materialization
Where mathematically equivalent, replace explicit dense softmax allocation with stable reductions.

For argmax-based confidence:
- Compute the maximum logit.
- Compute log-sum-exp over the vocabulary.
- Derive the maximum-token probability.
- Preserve the required numerical precision.
Evaluate ties, extreme values and nonfinite inputs.

This optimization does not automatically eliminate the original dense logits tensor.
Experiment 3: Chunked vocabulary projection
Where the architecture exposes compatible hidden states and output projection:
- Project vocabulary chunks.
- Compute incremental log-sum-exp.
- Track argmax or required top-k candidates.
- Avoid retaining unnecessary chunks.
Verify mathematical equivalence for supported sampling modes.

Do not claim exact stochastic sampling equivalence unless the algorithm actually preserves the intended distribution.
Experiment 4: Selective position projection
For compatible models:
- Identify positions whose logits are actually required.
- Gather hidden states for those positions.
- Apply the model's correct vocabulary projection.
- Scatter predictions back into the appropriate request state.
Preserve:
- Correct final normalization
- Logits scaling
- Output-head bias
- Weight tying
- Architecture-specific transformations
- Position mapping
- Special-token constraints
Do not remove necessary token positions from Transformer attention merely because their vocabulary logits are not needed.

Selective vocabulary projection and sparse Transformer computation are different optimizations.
Experiment 5: Optional fused kernels
Only if profiling demonstrates a bottleneck, investigate a Triton or CUDA implementation of:
- Stable confidence reduction
- Top-k candidate processing
- Masked position gathering
- Chunked reduction
First establish a correct PyTorch baseline.

Benchmark:
- Numerical error
- Exact argmax agreement where expected
- Confidence error
- Peak memory
- Kernel execution latency
- End-to-end inference latency
- Compilation overhead
Use representative vocabulary sizes and active-position counts.

Include unsuccessful workloads.

A kernel-level improvement is not automatically an end-to-end model speedup.

If the optimization cannot be integrated correctly with a selected architecture, keep it as an isolated experimental component and document that distinction.

17. Phase 9 — CacheLab
Implement caching experiments only after uncached reference inference is correct.

Study Fast-dLLM and Fast-dLLM v2.

Understand why ordinary autoregressive KV caching is not directly equivalent to caching representations inside a bidirectional denoising process.

In a bidirectional model, token changes can alter contextual representations of other positions.

Separate:
1. No caching.
2. Model-supported exact caching.
3. Approximate caching.
4. Periodic refresh.
5. Model-specific hierarchical block caching.
Define explicit cache capability metadata.

Do not enable approximate caching by default.

Investigate invalidation criteria such as:
- Changed token positions
- Active block changes
- Number of denoising steps since refresh
- Confidence instability
- Model-specific cache constraints
Where available, compare against an upstream implementation rather than constructing an unnecessarily incompatible cache.

Measure:
- Cache memory
- Cache reuse count
- Cache refresh count
- Forward-pass latency
- Logits divergence
- Argmax disagreement
- Task-quality changes
- End-to-end latency
Clearly distinguish exact numerical equivalence from approximate quality preservation.

The cache subsystem should be deferred if the selected small models do not expose a defensible integration path.

Do not present mock cache behavior as real inference acceleration.

18. Phase 10 — Request scheduling and batching
After single-request inference is stable, build a lightweight request scheduler.

Begin with one GPU worker.

Do not introduce distributed execution.

Request metadata:
- Arrival timestamp
- Model
- Task class
- Prompt length
- Requested output length
- Estimated memory
- Estimated execution cost
- Priority
- Optional deadline
- Cancellation state
Implement baseline schedulers:
1. Sequential execution.
2. FIFO queue.
3. Fixed-size batching.
4. Length-bucketed batching.
5. Memory-budget-aware batching.
Optional experimental schedulers:
- Shortest-estimated-processing-time scheduling.
- Deadline-aware scheduling.
- Aging-based fairness.
- Denoising-step interleaving where model support permits.
Batch compatibility must account for:
- Model revision
- Precision
- Attention implementation
- Block structure
- Generation configuration
- Padding semantics
- Cache state
- Model-specific sampler constraints
Do not batch incompatible requests merely because tensor shapes can be padded.

Preserve per-request completion and cancellation semantics.

If continuous batching requires unsupported changes to model internals, defer it rather than implementing a simulation and labeling it real continuous batching.

Build an arrival-workload generator.

Support:
- Uniform arrivals
- Bursty arrivals
- Mixed prompt lengths
- Mixed output lengths
- Mixed priorities
Use fixed seeds for reproducibility.

Measure:
- Requests completed per second
- Queue latency
- End-to-end p50 latency
- End-to-end p95 latency
- Tail latency
- GPU memory
- Batch utilization
- Rejection rate
- Fairness
- Deadline attainment
- Head-of-line blocking
Tail percentiles must be interpreted in relation to sample size.

Account for queue delay when reporting service performance.

19. Phase 11 — Lightweight serving interface
Once the engine is reliable, expose it through a minimal HTTP API.

Suggested endpoints:
GET  /health
GET  /v1/models
GET  /v1/capabilities
GET  /v1/runtime/status
POST /v1/generate
POST /v1/infilling
POST /v1/requests/{request_id}/cancel
GET  /v1/requests/{request_id}
Expose infilling only for models with verified support.

A generation request may contain:
{
  "model": "tiny-a2d-mdlm",
  "prompt": "Explain quantum superposition.",
  "max_new_tokens": 64,
  "policy": "reference",
  "seed": 42,
  "trace_level": "request"
}
Response should include:
- Request ID
- Model revision
- Output
- Completion status
- Termination reason
- Actual output length
- Requested policy
- Executed policy
- Fallback information
- Relevant latency metrics
Implement:
- Input validation
- Request-size limits
- Queue limits
- Timeouts
- Cancellation
- Graceful shutdown
- Model loading errors
- Structured error responses
Bind to localhost by default.

Do not expose unauthenticated model-serving endpoints publicly.

If an OpenAI-compatible interface is added, document which endpoint semantics are supported and which are not.

Do not claim complete OpenAI API compatibility without testing it.

For intermediate denoising updates, use an explicitly experimental event format.

Distinguish provisional revisions from finalized output.

20. Phase 12 — Scientific benchmark suite
This is a mandatory flagship deliverable.

Create benchmarks that distinguish model quality from runtime performance.
Workload A: Structured output
Tasks:
- Valid JSON
- Required fields
- Schema-constrained records
- Simple transformations
Measure:
- JSON parse success
- Schema validity
- Required-field accuracy
- Value correctness
Do not count syntactic validity as complete semantic correctness.
Workload B: Code generation
Investigate:
- HumanEval
- MBPP
- EvalPlus
Use appropriate subsets for small models.

Include simpler synthetic programming problems if standard benchmarks are too difficult.

Code execution must occur in a properly isolated environment.

Do not run untrusted generated code directly on the host.

If strong isolation is unavailable, report static checks separately and defer execution-based evaluation.

Measure:
- Functional correctness
- Syntax validity
- Pass@1 under a defined sampling procedure
- Execution timeout rate
Workload C: Code infilling
Use tasks with explicit immutable prefixes and suffixes.

Measure:
- Context preservation
- Correct insertion
- Functional correctness
- Completion latency
- Output length
Do not assume autoregressive baselines support native infilling.

Use an appropriate FIM-capable comparator or clearly documented alternative.
Workload D: Short-answer question answering
Use reproducible datasets and normalized evaluation.

Measure:
- Exact match
- Token-level F1 where appropriate
- Invalid responses
- Completion latency
Workload E: Variable-length text generation
Evaluate:
- Short completion
- Longer completion
- EOS handling
- Incomplete masks
- Truncation behavior
- Overgeneration
Do not rely on another LLM's subjective judgment as the only quality metric.
Workload F: Stress and serving benchmarks
Construct workloads that vary:
- Prompt length
- Output length
- Batch size
- Arrival rate
- Memory budget
- Task mixture
- Decoding configuration
Keep synthetic performance workloads separate from semantic-quality datasets.
Experimental scale
Begin with a small smoke suite of approximately 5–10 examples per supported task.

For exploratory calibration, expand to tens of examples per task.

For final evaluations, target approximately 100–300 examples per important task where compute and dataset availability permit.

Larger samples are preferred for narrow quality tolerances and statistical comparisons.

Do not claim that a small exploratory sample demonstrates precise noninferiority.

Estimate total forward-pass cost before launching large experiments.

Allow experiment cancellation and resume from completed records.

21. Baseline requirements
The project must have strong, transparent baselines.
Baseline 1 — Official dLLM sampler
Same model, same prompt, same revision, same precision and comparable settings.

This is the primary baseline for measuring runtime improvements.
Baseline 2 — DiffusionServe reference implementation
Our own unoptimized execution path.

This isolates improvements introduced by individual subsystems.
Baseline 3 — Established diffusion acceleration
Use a compatible upstream acceleration method such as Fast-dLLM or another verified implementation.

If integration is incompatible with the chosen model, document why.

Do not manufacture a weak substitute and label it an official baseline.
Baseline 4 — Autoregressive model
Use a comparably sized trained autoregressive model, ideally from the same underlying model family where appropriate.

Investigate:
- Qwen3-0.6B
- Qwen2.5-Coder-0.5B-Instruct
Verify model variants and supported generation settings.

Control reasoning or thinking modes when applicable.

Compare similar task capabilities and output requirements.

Same parameter count alone does not establish equivalent model quality.

Report actual parameter counts, architecture differences and quality differences.
Baseline 5 — Strong autoregressive inference backend
Where hardware and dependencies permit, evaluate a reliable optimized autoregressive backend.

An optimized diffusion runtime should not be declared superior to autoregressive inference solely because it beats a deliberately inefficient Python loop.

Separate:
- Same-model runtime improvement.
- Cross-architecture quality comparison.
- Cross-system serving comparison.

22. Metrics and scientific methodology
Implement standardized metrics.
Performance
- End-to-end response completion latency
- Model execution latency
- Time to first finalized block, where applicable
- Time to first stable output
- Completed output tokens per second
- Completed requests per second
- Model forward passes per request
- Committed tokens per forward pass
- p50 latency
- p95 latency
- p99 latency only when sample size justifies reporting it
For full-sequence diffusion, time to first provisional prediction must not be compared directly against autoregressive time to first finalized token.

Define all responsiveness metrics precisely.
Memory
- Peak allocated VRAM
- Peak reserved VRAM
- Device-level peak memory where measurable
- Model resident memory
- Incremental request memory
- Intermediate memory overhead
- OOM count
- Admission rejection rate
Quality
- Exact match
- Functional code correctness
- Schema validity
- Constraint satisfaction
- Completion rate
- Incomplete output rate
- Output-length distribution
- Per-task error categories
Efficiency
- Latency per completed request
- GPU time per successful request
- Forward passes per correct response
- Quality-qualified throughput
- Energy per completed response, if reliable measurement is available
Laptop GPU power measurements may be incomplete or noisy.

If energy is estimated through sampled power readings, label it as an estimate.

Do not claim whole-system energy savings from GPU-only telemetry.
Benchmark protocol
- Use warm-up runs.
- Separate cold-start and steady-state results.
- Synchronize appropriately.
- Record repeated measurements.
- Fix random seeds where suitable.
- Randomize or alternate experiment order.
- Record software versions.
- Record hardware settings.
- Record temperature and power information if available.
- Keep the laptop plugged in for controlled performance measurements.
- Avoid unrelated GPU workloads.
- Record thermal throttling when detected.
- Preserve raw results.
Use at least several repeated performance measurements for each stable configuration.

For larger evaluations, use paired comparisons and appropriate confidence intervals.

Do not treat repeated runs of one prompt as independent semantic-quality samples.

Use bootstrap confidence intervals where appropriate.

Report practical effect sizes rather than relying exclusively on statistical significance.

23. Ablation studies
Conduct targeted ablations.

Ablation A:
- Reference runtime
- Reference runtime plus MemoryGuard
Ablation B:
- Full dense softmax
- Stable reduction
- Chunked projection
- Selective position projection
Ablation C:
- Fixed schedule
- Confidence-based schedule
- Confidence plus stability
- Calibrated schedule
Ablation D:
- No cache
- Supported exact cache
- Approximate cache
- Different refresh policies
Ablation E:
- Sequential requests
- Fixed batches
- Length buckets
- Memory-aware batches
Ablation F:
- Global policy calibration
- Task-specific calibration
- Calibration transferred across models
- Calibration transferred across sequence lengths
Only include ablations for actually implemented features.

Ensure that changing multiple components simultaneously does not prevent attribution of measured improvements.

24. Required experiment registry
Create named experiment configurations.
E00_environment_validation
E01_reference_model_correctness
E02_memory_scaling
E03_memory_prediction
E04_admission_control
E05_confidence_decoding
E06_quality_calibration
E07_logits_memory_optimization
E08_cache_accuracy
E09_request_batching
E10_autoregressive_comparison
E11_cross_workload_generalization
E12_final_ablation
Each experiment must have:
- YAML configuration
- Research question
- Model revisions
- Dataset information
- Seeds
- Software environment
- Command used
- Raw output path
- Processed output path
- Execution status
- Error records
- Methodology notes
Experiment records must survive interrupted runs.

Support resuming incomplete experiments.

Use atomic result writes where appropriate.

Never replace failed or unfavorable results with fabricated successful outputs.

Clearly identify synthetic, simulated and real GPU measurements.

25. Visualization and reporting
Generate professional scientific figures directly from recorded data.

Required figures when relevant data exists:
1. Latency versus generation length.
2. Peak VRAM versus sequence length.
3. Memory prediction versus observed memory.
4. Memory prediction residuals.
5. OOM and rejection rates.
6. Quality versus completion latency.
7. Quality-latency Pareto frontier.
8. Quality versus denoising steps.
9. Mask resolution across denoising steps.
10. Committed tokens per forward pass.
11. Throughput versus batch size.
12. Tail latency versus arrival rate.
13. Cache refresh cost.
14. Logits-processing memory comparison.
15. Diffusion versus autoregressive workload comparison.
16. Ablation summary.
Use units, readable labels and meaningful legends.

Include uncertainty intervals where appropriate.

Do not use misleading axis ranges.

Do not generate illustrative charts and label them experimental results.

If data is unavailable, mark the figure as pending rather than filling it with synthetic values.

Use a simple, professional technical style.

The project does not require a complex frontend dashboard.

A static HTML report, Markdown report or lightweight trace viewer is sufficient.

26. Correctness and testing requirements
Implement meaningful tests for every core subsystem.
Model and tokenizer tests
- Supported model capability detection
- Missing tokenizer fields
- Mask token validation
- EOS behavior
- Attention-mask construction
- Context-length enforcement
Runtime tests
- Valid state transitions
- Invalid state transitions
- Prompt preservation
- Immutable suffix preservation
- Mask resolution
- Termination
- Cancellation
- Bounded retries
Numerical tests
- Stable softmax reductions
- Log-sum-exp accuracy
- Argmax agreement
- Extreme logits
- Ties
- Nonfinite values
- FP16 and BF16 tolerances
- Chunked projection parity
- Selective projection parity
Memory tests
- Analytical estimator arithmetic
- Monotonicity where expected
- Safety-margin application
- Admission decisions
- Concurrent request accounting
- Failure recovery
- Unsupported budget handling
Scheduler tests
- FIFO ordering
- Compatible batching
- Incompatible request separation
- Fairness behavior
- Queue saturation
- Cancellation during execution
- Deadline handling
Calibration tests
- Dataset separation
- No leakage from final test data
- Unsupported configuration rejection
- Pareto frontier correctness
- Infeasible quality constraints
- Out-of-distribution fallback
Integration tests
- Real checkpoint load
- Reference model generation
- DiffusionServe generation
- CLI execution
- Trace export
- Benchmark result serialization
- API request lifecycle
Regression tests
Every confirmed bug should receive a regression test where practical.

Separate quick CPU tests, optional model-download tests and real GPU tests.

Do not mock the entire inference engine and call it end-to-end validation.

Record all skipped tests and their reasons.

27. CLI and developer experience
Implement a small, coherent CLI.

Target commands:
diffserve doctor

diffserve models list

diffserve models inspect \
    --model tiny-a2d-mdlm

diffserve generate \
    --model tiny-a2d-mdlm \
    --prompt "Explain quantum error correction." \
    --max-new-tokens 64 \
    --policy reference

diffserve trace \
    --model tiny-a2d-mdlm \
    --prompt "The future of computing is" \
    --max-new-tokens 32

diffserve profile-memory \
    --config configs/experiments/memory.yaml

diffserve calibrate \
    --config configs/experiments/calibration.yaml

diffserve benchmark \
    --config configs/experiments/baseline.yaml

diffserve report \
    --run-dir results/raw/example-run

diffserve serve \
    --model tiny-a2d-mdlm
These are proposed commands. Keep the final CLI consistent with actual implemented features.

Provide helpful errors.

Support machine-readable output for automation.

Avoid excessive terminal animations and unnecessary visual effects.

Create several short Python API examples.

A researcher should be able to install the package, inspect compatibility, run a reference model and export a trace without reading the entire codebase.

28. Documentation requirements
The README should contain:
1. Concise project introduction.
2. Actual problem being addressed.
3. Architecture diagram.
4. Current supported model matrix.
5. Installation.
6. Hardware requirements.
7. Quick start.
8. Example commands.
9. Real benchmark results, if available.
10. Reproducibility instructions.
11. Known limitations.
12. Citation.
13. Contribution instructions.
Create additional documents:
- docs/architecture.md
- docs/diffusion_primer.md
- docs/model_adapters.md
- docs/memory_management.md
- docs/decoding_policies.md
- docs/quality_calibration.md
- docs/benchmark_methodology.md
- docs/reproducibility.md
- docs/limitations.md
- docs/hardware_compatibility.md
Explain mathematical concepts clearly.

Use equations where useful.

Explain why diffusion model inference differs from ordinary autoregressive decoding.

Explain both exact and approximate optimizations.

Explain why confidence does not guarantee semantic correctness.

Explain why GPU memory estimation cannot guarantee the absence of all allocation failures.

Do not use exaggerated marketing phrases.

Do not claim production readiness unless it is demonstrated.

Do not describe DiffusionServe as outperforming NVIDIA, vLLM, SGLang or commercial systems without a valid direct comparison.

29. Technical research report
After actual experiments, prepare a research-style technical report.

Suggested title:

"DiffusionServe: Characterizing and Optimizing Diffusion Language Model Inference Under Consumer GPU Memory Constraints"

Suggested structure:
1. Abstract
2. Introduction
3. Background
4. Related work
5. Hardware constraints
6. Runtime architecture
7. Memory modeling
8. Decoding calibration
9. Experimental methodology
10. Results
11. Ablation studies
12. Failure analysis
13. Threats to validity
14. Limitations
15. Future work
16. References
17. Reproducibility appendix
Begin drafting methodology before the final experiments.

Write results only after measurements exist.

Include negative results.

For example, if diffusion inference is slower than autoregressive inference for short-answer tasks, investigate why.

Potential explanations could include:
- Too many model forward passes
- Large dense vocabulary projections
- Insufficient useful parallel commitments
- Small-model quality limitations
- Cache refresh overhead
- Unoptimized attention kernels
- Padding inefficiencies
Treat these as hypotheses requiring evidence.

Do not automatically attribute unfavorable results to hardware limitations.

Distinguish preprints, peer-reviewed papers and company performance claims.

Verify references and bibliographic metadata.

Do not fabricate authors, DOIs or publication venues.

30. Open-source contribution strategy
Investigate whether individual DiffusionServe components could be useful upstream.

Potential targets:
- dLLM
- dInfer
- Fast-dLLM
- Relevant Hugging Face model repositories
- SGLang
- vLLM
Possible contributions:
- Reproducible low-VRAM benchmark configurations.
- Model compatibility fixes.
- Correctness regression tests.
- Memory profiling utilities.
- Documentation improvements.
- Selective logits-processing experiments.
- Reproducible bug reports.
- Small validated optimization patches.
Prioritize a narrow, useful contribution over attempting to merge the entire project upstream.

Read contribution guidelines.

Inspect existing issues and pull requests to avoid duplication.

Prepare contribution-ready patches locally.

Do not automatically publish issues, submit pull requests, contact researchers or modify external repositories without explicit authorization.

Respect upstream licenses.

Maintain attribution for adapted code.

Include third-party notices where required.

Do not copy entire upstream repositories into the project without necessity and appropriate licensing.

31. Acceptance criteria and performance targets
These targets are engineering objectives, not predetermined experimental results.
Minimum viable release
Must contain:
- One real trained diffusion model.
- A correctly functioning reference-compatible runtime.
- Hardware inspection.
- Step-level tracing.
- Memory profiling.
- Conservative memory admission control.
- Reproducible benchmark configuration.
- Documented installation.
- Meaningful correctness tests.
Research-grade release
Should additionally contain:
- Two compatible diffusion architectures where feasible.
- Multiple decoding policies.
- Quality calibration.
- Held-out evaluation.
- Autoregressive comparison.
- Memory optimization experiments.
- Ablation studies.
- Raw experimental data.
- Technical report.
Advanced release
May additionally contain:
- Memory-aware batching.
- Cache optimization.
- Custom Triton or CUDA kernels.
- Lightweight serving.
- Upstream contribution-ready components.
Investigate whether the system can achieve:
- Meaningful peak-memory reduction.
- Fewer avoidable allocation failures.
- Lower latency at comparable quality.
- Better quality-qualified throughput.
Do not force arbitrary percentage improvements.

If no substantial improvement is achieved, the project can still be successful if it produces a correct reusable runtime and a credible characterization of the underlying constraints.

Engineering utility and reliable evidence take precedence over a favorable headline number.

32. Implementation priorities
Follow this order.

P0:
1. Research and environment validation.
2. Official reference model.
3. Model adapter.
4. Correct denoising engine.
5. Trace system.
6. Memory measurement.
7. Memory admission control.
8. Baseline evaluation.
P1:
9. Decoding policy experiments.
10. Quality calibration.
11. Logits-memory optimization.
12. Autoregressive comparison.
13. Scheduling and batching.
14. Technical report.
P2:
15. Approximate caching.
16. Custom GPU kernels.
17. Optional quantization.
18. Advanced model integrations.
19. Serving extensions.
20. Upstream contribution preparation.
Do not jump to P2 while P0 contains unresolved correctness problems.

Do not train a foundation model from scratch.

Do not attempt to load 7B, 8B or larger models onto the GPU without a verified memory-compatible strategy.

Do not make larger models a prerequisite for completing the project.

33. Mandatory review checkpoints
At the end of each phase, produce a structured review.
PHASE REVIEW

Completed functionality:
Actual files changed:
Research sources consulted:
Reference implementations compared:
Tests executed:
Tests passed:
Tests failed:
GPU experiments executed:
Measured results:
Unexpected behavior:
Known limitations:
Technical debt:
Next recommended action:
Gate status: PASS / FAIL / BLOCKED
If gate status is FAIL or BLOCKED, investigate before starting dependent work.

Every three major phases, conduct an architecture-wide audit.

Check:
- Whether the design remains aligned with the project objective.
- Whether unnecessary complexity has accumulated.
- Whether abstractions hide model-specific differences.
- Whether benchmark methodology remains valid.
- Whether dependencies remain justified.
- Whether findings contradict the original assumptions.
- Whether new research changes implementation priorities.
Re-read the original specification.

Research relevant developments published since the previous review where internet access permits.

Update the prior-art matrix.

Preserve historical decisions in the decision log.

34. Final repository audit
Before declaring the project complete, independently audit the repository.

Verify:
- Clean installation.
- Fresh environment reproducibility.
- Real checkpoint compatibility.
- Correctness against upstream.
- Test results.
- Hardware claims.
- Numerical accuracy.
- Memory measurement correctness.
- Quality measurement methodology.
- Benchmark fairness.
- Raw data availability.
- Figure consistency.
- Documentation accuracy.
- Licensing.
- Security of optional model loading.
- Safe execution of generated code.
- Absence of hardcoded credentials.
- Absence of unnecessary large files.
- Absence of invented benchmark data.
- Absence of unsupported novelty claims.
Run the quick-start instructions from a fresh environment if feasible.

Verify that every headline result can be traced to a real experiment artifact.

Prepare a final report containing:
1. What was successfully built.
2. What was actually tested.
3. What performance improvements were observed.
4. What optimizations failed.
5. What remains unresolved.
6. Which components are independently useful.
7. Which components could be contributed upstream.
8. What limitations are imposed by the hardware.
9. Recommended next research experiments.
Do not conceal weak results.

35. Start execution
Begin with Phase 0 and the targeted research phase.

Do not immediately generate every file in the proposed repository structure.

First inspect the machine and existing workspace.

Then:
1. Create PROJECT_SPEC.md.
2. Create AGENTS.md.
3. Establish the isolated development environment.
4. Generate the hardware capability report.
5. Research the model-loading path and reference samplers.
6. Write the initial prior-art matrix.
7. Select the smallest suitable trained diffusion checkpoint.
8. Execute its official inference procedure.
9. Record actual output, memory usage and latency.
10. Conduct the first review checkpoint.
11. Progress to the runtime implementation only after the reference baseline is established.
Work methodically and autonomously within the available execution permissions and hardware limits.

If the session ends, ensure another Codex session can resume using the persistent specification, progress files, research records, experiment registry and decision log.

Build DiffusionServe as an actual research-engineering system, not as an impressive-looking collection of unvalidated code.


