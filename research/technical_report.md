# What changed when a small diffusion model ran on an 8 GB laptop?

## 1. Abstract
We evaluated greedy masked and block diffusion on one RTX 5050 Laptop GPU. In the longer of two projection trials, computing only active vocabulary rows reduced mean peak PyTorch allocation by 248.7 MiB. It increased mean wall latency by 25.9 ms. On a small held-out pilot neither diffusion baseline passed any strict task check. The fastest calibrated QA choice also failed. This work supports a narrow memory result and provides tools for reproducing negative results.

## 2. Introduction
A user choosing an inference policy needs the memory peak, time to a final response and evidence that the response meets an application contract. A high count of parallel commitments can hide wrong answers or rapid EOS. We compare these axes separately.

## 3. Background
The [primer](../docs/diffusion_primer.md) introduces the absorbing state. A denoiser revisits unresolved positions. Earlier positions can depend on later positions in MDLM. In BD3, only the current block can depend on keys in the current block. This distinction determines when prefix reuse is defensible.

## 4. Related work
The [review](literature_review.md) covers discrete diffusion, block factorization, Fast-dLLM, dInfer, TCDA, serving schedulers and adaptive caches. In particular the memory-footprint paper already budgets logits. We do not claim priority for that idea. The contribution here is a small, testable runtime and paired evidence on a consumer machine.

## 5. Hardware constraints
The [hardware report](../results/hardware.json) identifies compute capability 12.0, BF16 support, CUDA 13.0 and 8,518,369,280 device bytes exposed by PyTorch. The initially free capacity was smaller. The Windows display and allocator share the card. Forced flash SDPA failed. Main experiments used Python 3.13.15, PyTorch 2.13.0 and Transformers 4.57.0. The second environment is recorded separately.

## 6. Runtime architecture
The runtime separates immutable prompt tokens from editable coordinates. It supplies explicit attention and positions to the Qwen2 decoder, projects final hidden states, ranks eligible sites and checks for remaining masks. The scheduler owns one resident adapter. Requests with differing sampling options do not co-batch. The [HTTP record](../results/http.json) captures real generation, infilling and cancellation.

## 7. Memory modeling
The lower-order weight term is parameter count times element size. The full head scales as batch × physical length × vocabulary × element size. One more transient term often comes from probabilities. Workspace and attention estimates use a deliberately generous bound. [MemoryGuard](../docs/memory_management.md) takes the minimum of driver capacity plus reusable blocks and the remaining software limit.

Across 117 attempts, 105 completed and 12 were rejected before execution. No observed physical OOM provides a basis for claiming prevention. On 51 held-out timing observations, analytical and conservative mean absolute errors were both 1,105,027,012 bytes. The nearest lookup averaged 317,834,692 bytes but underpredicted one increment by 628,398,592 bytes. In [offline replay](../results/raw/memory/analysis.json), the conservative rule falsely rejected 30 at 2 GiB and 12 at 4 GiB. H1 remains unresolved. These counts exclude workloads rejected during collection.

![Memory scaling and residuals](../results/figures/memory.png)

## 8. Decoding calibration
The [selection table](../results/raw/pilot/table.json) has two unique calibration prompts per task. A 50% floor permits one correct response. The fastest eligible QA policy was rank with four steps. JSON had no eligible policy. The fallback used reference. On two new QA prompts the selected candidate scored zero. The [oracle](../results/raw/pilot/selection.json) is retrospective and cannot be used online. There is no guarantee that a future answer satisfies any semantic threshold.

![Calibration, commitment counts and mask resolution](../results/figures/quality.png)

## 9. Experimental methodology
See the [pre-experiment plan](../docs/benchmark_methodology.md). The pilot uses a fixed 16-position cap and seed 42. Each policy has three timing repeats on each prompt after a separate cold call. Policy order is shuffled inside each repeat. Across models, separate processes ran at different times. Wall timing covers tokenization through final decoding in the measured path. No model loading is included. CUDA events partition device work. AR uses a standard greedy cached loop. Outputs before EOS determine actual length. Allocation is a batch high-water value. The two-step memory sweep isolates capacity and does not estimate task utility.

Structured JSON requires a parseable object with exactly the expected fields, types and values. A Markdown fence fails. QA accepts normalized tokens only. Completion and insertion use narrow target strings. Functional code scoring uses one greedy generation per chosen task, first fenced Python block or entire output, and original HumanEval assertions in separate WebAssembly stores. This is a selected subset with a chat prompt and a 64-token cap. It does not estimate full-suite performance.

## 10. Results
From [per-task summaries](../results/processed/summary.csv), the 16-token runs averaged the following times.

|Model and policy|QA ms|JSON ms|QA exact|Strict JSON|
|---|---:|---:|---:|---:|
|Coder MDLM reference|1095.3|1031.2|0/2|0/2|
|Coder MDLM rank|323.4|286.6|0/2|0/2|
|Coder BD3 reference|969.6|969.9|0/2|0/2|
|Coder AR|166.4|909.5|2/2|0/2|
|General Qwen2.5 AR|218.0|1123.1|2/2|0/2|

The MDLM reference had zero visible QA tokens on average. Both AR controls returned correct numbers, but wrapped JSON in Markdown. No useful speed advantage was demonstrated on these tasks. H2 and H5 lack support here. [HumanEval](../results/raw/code-final) passed IDs 23 and 28 and failed 2, 13 and 27. The first run stopped when a known correct solution exceeded 500 million guest fuel units. The complete run used two billion for all candidates and controls. Guest smoke tests checked success, failure and exhaustion. No generated code ran under host Python.

## 11. Ablation studies
The [ablation table](../results/processed/ablation.csv) compares two prompts with 39 and 439 input tokens, 16 generated positions and four denoising steps. Each row below is the mean of three measurements for the longer input.

|Method|Peak allocated MiB|Completion ms|
|---|---:|---:|
|Dense|1247.2|269.7|
|Selective|998.5|295.6|
|Chunked|1040.3|389.6|
|Hybrid|998.5|660.3|
|Stable dense reduction|1643.4|431.9|
|Approximate refresh every two|1252.6|297.4|
|Approximate refresh every four|1252.6|312.1|

On the shorter input selective took 261.7 ms versus 303.0 ms. Both sampled outputs matched dense exactly. In the [head-only test](../results/head.json), all compared methods agreed on argmax at 8, 64 and 128 active positions. Largest observed probability error against dense BF16 was below 0.0018. A [profiler sample](../results/profile.txt) shows matrix multiplication dominated that head call. No custom compiler was used. H3 is supported for these shapes.

Periodic reuse every four steps changed both prompts' outputs. No accuracy drop could be established from a zero baseline. H6 remains unresolved. The 32-position and BD3 transfer probes still failed strict checks. They cannot isolate the cause of poor generalization (H7). Detailed tracing on the longer input averaged 301.5 ms versus 329.6 ms with events off. The small noisy sample does not establish negative overhead.

![Projection and task comparison](../results/figures/comparison.png)

For [30 queue trials](../results/processed/queue.csv), each of eight arrivals per trial had a two-second deadline. The burst setting submitted four requests together twice. The memory policy averaged 7.50 completed requests/s versus 4.12 sequential, with mean within-trial p95 of 670 versus 1,538 ms. Fixed batching reached 7.67 requests/s. Under uniform arrivals memory-aware batching averaged 3.60 versus 4.02 sequential with worse tail latency. H4 is workload-dependent. These are completion rates. They do not imply correct answers. Two FIFO requests missed the deadline. Each p95 uses at most eight completions.

![Queue and compute measurements](../results/figures/scheduling.png)

## 12. Failure analysis
BD3 full recomputation diverged from the reference trajectory at the sixth step of one case. Following the same prefix cache layout restored parity. Small numerical rank changes are plausible, but a causal mechanism was not proven. Disabling embedding tying raised loaded parameters from 494,032,768 to 630,167,424 without fixing the three displayed MDLM outputs. The long default schedule produced more readable code on some prompts. The first pilot exposed sensitivity to formatting and length.

## 13. Threats to validity
Two examples per task yield a 50 percentage point change per answer. Latencies vary with power, cold initialization and other processes. The output length cap, strict task rubric, checkpoints' training data and controls' differing implementation overhead confound comparisons. Memory testing was censored by pre-admission. Repetitions are not independent semantic samples.

## 14. Limitations
See [release boundaries](../docs/limitations.md). There is no statistical noninferiority certification, live multi-tenant evaluation, broad backend coverage or direct external serving baseline. A larger experiment should freeze its environment before collection and include nondegenerate tasks.

## 15. Future work
Start with 100 independent prompts per group, separate exact JSON compliance from fence-tolerant extraction, pair repeated AR and diffusion runs in randomized order, and measure false rejections on additional safe shapes. Compare a calibrated residual margin with the present analytical envelope. Validate any fused implementation against the real head before testing latency.

## 16. References
The [bibliography](references.bib) and [source matrix](prior_art_matrix.csv) identify preprints by arXiv number and link the ICML proceedings and ACL resources. Source review is recorded [separately](../docs/research_log.md). No vendor throughput numbers are used as baselines.

## 17. Reproducibility appendix
Follow [setup and replay](../docs/reproducibility.md) and the [experiment index](../docs/experiment_registry.md). The evidence tests recompute counts and headline allocation figures. The GPU suite compares full histories for three prompts per architecture. The [multiblock diagnostic](../results/multiblock.json) adds a partial final block. [The local upstream proposal](../contrib/README.md) checks transfer conservation independently of model downloads.
