DIFFUSIONSERVE — MASTER RESEARCH AND ENGINEERING SPECIFICATION
1. Role and project mandate
Act as a senior machine learning systems engineer, GPU performance engineer, inference runtime architect, research software engineer, and independent technical reviewer.

Your objective is to design, implement, validate, benchmark, document, and prepare for public release a research-grade inference runtime called DiffusionServe.

Repository name: diffusion-serve

Full project title:

DiffusionServe: Memory-Budgeted and Quality-Calibrated Inference for Diffusion Language Models on Consumer GPUs

The project must investigate emerging non-autoregressive language generation architectures, particularly masked discrete diffusion and block diffusion language models.

Do not treat this project as a conventional AI application.

Do not build another chatbot, API wrapper, model playground, generic benchmarking dashboard, or superficial paper reproduction.

The primary output must be a real inference execution engine with independently useful components, experimentally validated decoding strategies, memory management, reproducible benchmarks, and model-specific correctness guarantees.

This project is intended to demonstrate technical capabilities relevant to research engineering and ML infrastructure teams at organizations such as NVIDIA, Google DeepMind, Inception Labs, ByteDance Seed, Inclusion AI, Modular, Hugging Face, and emerging diffusion model companies.

However, do not optimize for superficial recruiter appeal. Optimize for genuine engineering quality and independently verifiable results.

2. Non-negotiable development methodology
Do not attempt to implement the entire project in one generation pass.

Treat this document as the persistent project specification.

At the beginning:
1. Save this specification into docs/PROJECT_SPEC.md.
2. Create a concise root-level AGENTS.md describing development rules.
3. Create docs/BUILD_STATUS.md.
4. Create docs/RESEARCH_LOG.md.
5. Create docs/DECISIONS.md.
6. Create docs/KNOWN_LIMITATIONS.md.
7. Inspect the existing repository and development environment.
8. Determine which prerequisites are already installed.
9. Research existing implementations before designing replacement components.
10. Establish explicit phase completion criteria.
After every two or three meaningful implementation tasks, perform a mandatory review cycle.

The review cycle must include:
- Rereading the relevant sections of PROJECT_SPEC.md.
- Reviewing all recently modified source files.
- Reviewing the associated upstream model implementation.
- Rechecking relevant research papers where the implementation depends on a research claim.
- Running relevant unit, integration, and regression tests.
- Comparing optimized behavior with reference behavior.
- Inspecting dependency compatibility.
- Checking GPU and RAM requirements.
- Identifying unnecessary complexity.
- Recording unresolved issues.
- Updating BUILD_STATUS.md.
- Updating the decision log whenever an important technical decision changes.
- Correcting identified problems before proceeding.
Do not advance through implementation phases merely because files have been created.

A phase is complete only when its deliverables actually function and its acceptance tests pass.

If a required test cannot run because the environment lacks CUDA, dependencies, internet connectivity, permissions, or hardware, explicitly record the test as blocked or unexecuted.

Never mark an unexecuted test as passing.

Preserve partially completed work and maintain clear instructions for resuming development in later Codex sessions.

Use meaningful Git commits when appropriate. Do not fabricate commit dates, development history, results, external endorsements, or authorship information.

Do not push code, publish a release, or submit upstream contributions without explicit user authorization.

3. Hardware and execution environment
Primary development machine:
- HP Victus laptop.
- AMD Ryzen 7 260 processor.
- NVIDIA GeForce RTX 5050 Laptop GPU.
- 8 GB nominal GPU VRAM.
- Approximately 80 W GPU power configuration.
- 24 GB system DDR5 RAM.
- Windows 11.
- Optional WSL2 Linux environment.
The runtime must prioritize this hardware.

Do not assume availability of:
- H100 GPUs.
- A100 GPUs.
- RTX 4090 or RTX 5090 GPUs.
- Multiple GPUs.
- Large cloud budgets.
- Enterprise CUDA infrastructure.
- More than 24 GB system RAM.
Implement an environment inspection tool before loading any model.

It must report:
- Operating system.
- Python version.
- PyTorch version.
- Transformers version.
- CUDA runtime version.
- NVIDIA driver version when obtainable.
- GPU name.
- Compute capability.
- PyTorch-supported CUDA architecture list.
- Total GPU memory.
- Currently available GPU memory.
- System RAM.
- Available disk space.
- BF16 support.
- FP16 support.
- Optional attention backend availability.
- Optional Triton availability.
- Model dependency compatibility.
Use an actively supported PyTorch CUDA build compatible with Blackwell SM120.

PyTorch 2.7 with CUDA 12.8 established official Blackwell support, but do not blindly install that historical release. Determine the appropriate currently available, compatible version based on official documentation and the upstream model requirements.

Run an actual CUDA tensor computation before declaring GPU compatibility.

Separately test each optional compiled extension. PyTorch supporting a GPU does not imply every external CUDA kernel supports it.

Provide a diagnostic command:

diffusion-serve doctor

Provide a CPU-only smoke-test configuration.

Do not silently fall back to CPU during GPU benchmarks. Report the actual execution device.

If CUDA acceleration is unavailable, continue developing CPU-testable components and clearly distinguish those tests from real GPU execution.

4. Research investigation requirements
Before substantial implementation, conduct a focused literature and source-code review.

Prioritize official papers, original repositories, model cards, conference publications, and issue trackers.

Do not treat research paper abstracts as complete algorithm specifications.

Read relevant mathematical formulations, decoding pseudocode, attention masks, implementation details, experimental settings, and limitations.

Where necessary, inspect the original repository code.
4.1 Foundational research
Study the following:

Structured Denoising Diffusion Models in Discrete State-Spaces — D3PM

https://arxiv.org/abs/2107.03006

Understand discrete corruption, transition matrices, absorbing states, and reverse processes.

Simple and Effective Masked Diffusion Language Models — MDLM

https://arxiv.org/abs/2406.07524

https://github.com/kuleshov-group/mdlm

Study absorbing-state masking, conditional token distributions, denoising objectives, and sampling.

Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models — BD3-LM

https://github.com/kuleshov-group/bd3lms

Study block-causal attention, diffusion within active blocks, completed block representations, and implications for cache reuse.

Large Language Diffusion Models — LLaDA

https://arxiv.org/abs/2502.09992

https://github.com/ML-GSAI/LLaDA

Study generation canvas construction, mask-token handling, position selection, confidence-based decoding, and semi-autoregressive block generation.

Dream 7B: Diffusion Large Language Models

https://arxiv.org/abs/2508.15487

Study architecture, sampling semantics, and differences from LLaDA.

Improved Large Language Diffusion Models — iLLaDA

https://arxiv.org/abs/2606.25331

Investigate more recent masked diffusion training and architecture developments.
4.2 Inference acceleration research
Study:

Fast-dLLM

https://arxiv.org/abs/2505.22618

https://github.com/NVlabs/Fast-dLLM

Understand approximate cache reuse, confidence-threshold parallel generation, and conditional dependency problems.

Fast-dLLM v2

https://arxiv.org/abs/2509.26328

Understand hierarchical caching, block diffusion, and sub-block generation.

dKV-Cache

https://arxiv.org/abs/2505.15781

Understand different cache reuse policies, accuracy degradation, and why standard autoregressive caching cannot generally be transplanted into a globally bidirectional diffusion model.

dLLM-Cache

https://proceedings.mlr.press/v306/liu26fi.html

Study adaptive caching and how measured computation savings relate to actual wall-clock latency.

Where and When to Commit: Candidate-Aware Decoding for Diffusion Language Models

https://arxiv.org/abs/2607.28166

Study candidate selection and early-exit risks.

Reliable Parallel Decoding in Masked Diffusion Language Models

https://arxiv.org/abs/2609.36452

Investigate confidence, prediction stability, and dependency-aware commitment.

One Schedule Does Not Fit All: Adaptive Inference Schedules for Diffusion Language Models

https://arxiv.org/abs/2611.25895

This is especially relevant to the proposed quality-calibration component. Study the methodology carefully and distinguish its existing contributions from the proposed project.
4.3 Serving systems research
Study:

dInfer

https://arxiv.org/abs/2510.08666

https://github.com/inclusionAI/dInfer

dLLM-Serve

https://arxiv.org/abs/2512.17077

DiLaServe

https://arxiv.org/abs/2606.29094

Sangam

https://arxiv.org/abs/2607.04206

SGLang dLLM Serving Roadmap

https://github.com/sgl-project/sglang/issues/
