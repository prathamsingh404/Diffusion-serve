# DiffusionServe

**Memory-budgeted inference and empirical policy selection for small diffusion language models.**

DiffusionServe runs trained Tiny-A2D masked and block diffusion models on a single consumer GPU. It checks whether a request fits, chooses a decoding schedule from measured data when available, and records how the model arrived at the final tokens. You can use the sampler, memory model, calibration functions, trace reader and queue independently.

[Technical report](research/technical_report.md) Â· [Experiment registry](docs/experiment_registry.md) Â· [Raw measurements](results/raw/) Â· [Phase reviews](docs/implementation_status.md) Â· [Known limitations](docs/limitations.md)

## What worked on an RTX 5050 Laptop GPU

|Question|Observed result|Evidence|
|---|---|---|
|Does the runtime reproduce the original sampler?|All 96 denoising states matched across three prompts per architecture. A second BD3 run matched 12 states across two blocks.|[MDLM](results/reference-mdlm.json), [BD3](results/reference-bd3lm.json), [test](tests/test_engine.py), [two blocks](results/multiblock.json)|
|Can the output head use less VRAM?|With a 439-token prompt and 16 new positions, selective projection reduced mean peak allocated memory from **1,247.2 to 998.5 MiB**. Mean completion time increased from **269.7 to 295.6 ms**.|[Three repeats per setting](results/processed/ablation.csv)|
|Did calibration preserve useful quality?|The selected QA policy missed both held-out answers. No diffusion policy passed either strict JSON prompt. The two AR controls solved both arithmetic prompts and returned fenced JSON, which failed the raw JSON requirement.|[Selections](results/raw/pilot/selection.json), [task scores](results/processed/summary.csv)|
|How conservative was admission?|117 attempts, 105 completed and 12 rejected. In a separate 4 GiB replay, the analytical and conservative rules each rejected 12 of 51 measured cases that would have fit.|[Memory evidence](results/raw/memory/analysis.json)|
|Did batching help?|In the burst experiment the memory-aware queue averaged 7.50 completed requests/s versus 4.12 sequential. Fixed batching reached 7.67. With uniform arrivals sequential performed better. None of the queue outputs passed the exact-answer check.|[30 trials](results/processed/queue.csv)|
|Could generated programs pass tests?|Two of five selected HumanEval problems passed their original assertions inside isolated WebAssembly guests.|[Code outputs](results/raw/code-final/), [runner](scripts/code_eval.py)|

**Interpretation.** The strongest positive result is a measured reduction in peak allocation for one workload. Exact sampler agreement says nothing about the truth of the answer. The small quality pilot failed its target. These results do not demonstrate general speed superiority or production readiness.

![Measured end-to-end trade-offs](results/figures/comparison.png)

In the upper plots case 1 has 39 prompt tokens and case 2 has 439. The lower plots compare the general AR control, BD3, Coder AR and MDLM in that order. Prompt counts are tiny. Each timing cell uses three repeats.

### Explore the evidence without a GPU

Download [results/reader.html](results/reader.html) or open it locally after cloning. The file is self-contained. Move the slider to see permanent commitments, including special tokens after EOS. Scroll down to compare measured allocator peaks, estimated components and calibration choices. GitHub shows HTML source in its file viewer. You can also read the [static memory](results/figures/memory.png), [quality](results/figures/quality.png) and [scheduling](results/figures/scheduling.png) plots.

## How a request runs

```mermaid
flowchart TD
    A[Python / CLI / localhost HTTP] --> B[Tokenizer and model capability checks]
    B --> C[Optional calibrated policy lookup]
    C --> D[Compatible queue or direct batch]
    D --> E{MemoryGuard}
    E -->|wait or reject| F[Explicit status]
    E -->|admit| G[Initialize immutable context and masks]
    G --> H[MDLM bidirectional or BD3 block attention]
    H --> I[Full, selective or chunked vocabulary head]
    I --> J[Rank eligible positions and commit]
    J -->|remaining masks| H
    J -->|finished| K[Check invariants and decode through EOS]
    K --> L[Final result and timing]
    J -.-> T[Optional step and position traces]
```

In an autoregressive model a past token cannot see the future. In MDLM the prompt and remaining masks can influence one another on every pass. Reusing their hidden representations is approximate. BD3 uses a physical block boundary and permits exact historical prefix reuse. The first uncached BD3 implementation diverged from the upstream history. Matching the upstream KV execution path corrected the discrepancy.

### Supported models

|CLI key or benchmark|Pinned checkpoint|Attention and supported features|
|---|---|---|
|`tiny-a2d-mdlm`|[Qwen2.5-Coder diffusion MDLM](https://huggingface.co/dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-mdlm-v0.1/tree/a284e895a6248256baf2f60502e54aba61b24c1a)|Bidirectional, right-padded, masked infilling, selective projection, optional approximate prefix cache|
|`tiny-a2d-bd3lm`|[Qwen2.5-Coder diffusion BD3](https://huggingface.co/dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-bd3lm-v0.1/tree/4bcf3a00ba6ec28d9cf9c3ebc4a5a5dc01c6023c)|Block-causal, left-padded, 32-token blocks, exact prefix cache and block-end EOS|
|`ar` and `coder` benchmark configs|[General Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct)|Greedy autoregressive controls only|
|`synthetic`|No weights|Deterministic CPU software fixture for CLI and tests|

Both trained diffusion models loaded 494,032,768 parameters with their declared embedding tying. An [untied diagnostic](results/reference-mdlm-untied.json) loaded 630,167,424. We kept upstream tying after inspecting the actual outputs. The Qwen3 and ModernBERT candidates were inventoried but remain unsupported. See [compatibility](research/model_compatibility.md).

## Installation

Use Python 3.11 for the current Windows lock. The historical performance study used Python 3.13. Run from the repo root so model and run paths resolve consistently. Windows PowerShell examples follow.

```powershell
git clone https://github.com/prathamsingh404/Diffusion-serve.git
Set-Location Diffusion-serve
uv venv --python 3.11
.\.venv\Scripts\Activate.ps1
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install -e ".[dev,bench,serve,code]"
diffserve doctor
```

For the recorded Windows dependency set, install `requirements-windows.txt` after the CUDA wheel, using `uv pip install -r requirements-windows.txt --only-binary :all:`, then install the local package with `uv pip install -e . --no-deps`. The grouped extras let you omit plotting, serving, testing and WebAssembly when unused. The runtime uses Transformers 5.27.1. Keep the historical dLLM checkout in its own environment. Both Tiny-A2D checkpoint histories were checked against the recorded references after migrating chat tokenization and cache cropping.

The tested laptop reports compute capability 12.0, driver 621.40, about 8 GB of VRAM and 24 GB nominal system RAM. Check your installed architecture list, actual matmuls and attention probes. The driver maximum CUDA version and wheel runtime can differ. Forced flash SDPA was unavailable here. The runtime does not require Triton, nvcc, Docker or a separate database. See [hardware details](docs/hardware_compatibility.md).

### CPU-only quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,bench,serve]"
diffserve doctor
diffserve generate --model synthetic --prompt "Test" --max-new-tokens 8
python -m pytest -m "not gpu" -q
```

The fixture generates deterministic test tokens. None of the reported model performance uses it. Trained model loading requires CUDA and fails explicitly when unavailable. `diffusion-serve doctor` is an alias.

### Download a trained checkpoint

```powershell
diffserve models list
diffserve models inspect --model tiny-a2d-mdlm
python scripts/fetch.py mdlm
diffserve generate --model tiny-a2d-mdlm --prompt "Write a Python function to add two numbers." --max-new-tokens 128 --steps 128
```

The downloader verifies pinned Hugging Face Git blobs and LFS digests and places assets under `.weights/<revision>`. Downloads can resume after an interrupted transfer. Each diffusion weight file is about 1.26 GB. Allow room for temporary files and optional controls. No model repository Python is executed. Fetch BD3 and the Coder AR baseline separately.

```powershell
python scripts/fetch.py bd3lm
python scripts/fetch.py ar
diffserve generate --model tiny-a2d-bd3lm --prompt "Explain recursion in one paragraph." --steps 32 --max-new-tokens 64
diffserve generate --model configs/models/tiny-a2d-mdlm.yaml --prompt "return " --suffix " # square" --max-new-tokens 8 --steps 4
```

The suffix marks immutable context. Returned text is only the insertion. The 32,768-token configuration limit includes physical padding and the output canvas. The budget controller can reject a much shorter request. An invalid context is never silently truncated.

## Inspect one execution

```powershell
diffserve trace --prompt "Return only JSON with key x and value 2." --max-new-tokens 32 --steps 16 --out trace.jsonl
diffserve replay trace.jsonl
```

The first JSONL record contains options, request status, prediction and allocator data. Each subsequent record shows one step. `canvas` contains committed IDs and remaining mask IDs. `predictions` are provisional. `selected` identifies committed positions. Detailed capture synchronizes device work and can expose private text through token IDs. Leave it off for normal timing. See [the included trace](results/trace.jsonl).

### Choosing a configuration

|Option|Meaning|
|---|---|
|`--policy reference`|Greedy low-confidence remasking with upstream transfer counts. The default CLI budget is 32 steps and 32 positions. Use 128 of each to reproduce the longer upstream example.|
|`fixed`, `rank`, `entropy`|Commit in position order, rank by stable FP32 confidence, or minimize entropy.|
|`threshold`, `stability`, `adaptive`|Expand scheduled commitments. Stability requires agreement across passes. Adaptive is restricted to BD3.|
|`--projection dense`|Project every processed position. Other options are stable, selective, chunked and hybrid.|
|`--cache upstream`|No cache for MDLM and prefix reuse for BD3. Use none for an explicit recomputation experiment. Approximate is MDLM-only.|
|`--budget 6`|Set a per-process software budget in GiB. No hardware partitioning.|
|`--policy auto`|Look up the task, revision, length and prompt range in a supplied calibration table.|

```powershell
diffserve generate --prompt "Answer only with a number. What is 2 + 5?" --max-new-tokens 16 --task qa --policy auto --quality 0.5 --table results/raw/pilot/table.json
diffserve generate --prompt "Explain binary search." --max-new-tokens 32 --steps 8 --projection selective --budget 4 --profiles results/raw/memory/profiles.json
```

Auto selection minimizes observed mean latency among eligible candidates. An infeasible or uncovered request falls back to reference with an explicit reason. The table is a pilot artifact. A candidate that met a calibration threshold can still fail on the next prompt. See [selection rules](docs/quality_calibration.md) and [decoding details](docs/decoding_policies.md).

## Python API

```python
from diffusionserve.engine import generate
from diffusionserve.memory import Guard
from diffusionserve.models import Adapter
from diffusionserve.state import Options, Request

model = Adapter("tiny-a2d-mdlm")
options = Options(length=32, steps=16, projection="selective")
batch = [Request("Write a Python sum function.", options),
         Request("Write a Python product function.", options)]
for result in generate(model, batch, Guard(budget=6)):
    print(result.status, result.reason, result.text, result.metrics.get("peak"))
```

Serialize calls to one adapter. Batch members must share options. Independent examples cover [trace export](examples/quickstart.py), [offline table lookup](examples/selection.py) and [memory-aware batching](examples/batch.py).

## Local serving

```powershell
diffserve serve --model tiny-a2d-mdlm --budget 6 --port 8000 --table results/raw/pilot/table.json
```

The API binds to 127.0.0.1. Keep it local. It has no authentication and retains recent state in memory. In a second PowerShell window submit and poll a job.

```powershell
$base = "http://127.0.0.1:8000"
$body = @{prompt="Describe a stack."; max_new_tokens=32; steps=16} | ConvertTo-Json
$job = Invoke-RestMethod "$base/v1/generate" -Method Post -ContentType "application/json" -Body $body
do {
    Start-Sleep -Milliseconds 200
    $result = Invoke-RestMethod "$base/v1/requests/$($job.request_id)"
} while ($result.status -in "QUEUED","ADMITTED","INITIALIZED","DENOISING","VALIDATING")
$result
```

|Endpoint|Contract|
|---|---|
|GET /health, /v1/models, /v1/capabilities, /v1/runtime/status|Readiness, resident model, features and queue occupancy|
|POST /v1/generate|Submit a request and receive HTTP 202 with request ID|
|POST /v1/infilling|Submit MDLM prefix in prompt and immutable suffix in suffix|
|GET /v1/requests/{id}|Read status, output after completion, reason, policies, fallback and timing|
|POST /v1/requests/{id}/cancel|Signal cooperative cancellation|

Include the correct model key in the body when serving BD3. The default queue capacity is 32 and the maximum batch size is four. Prompt and suffix each accept up to 8,192 characters. The server limits generation to 512 tokens and timeouts to 300 seconds. A full queue returns HTTP 429. There is no simulated token streaming or claim of OpenAI compatibility.

## Reproduce and test

```powershell
python -m pytest -m "not gpu" -q
$env:RUN_GPU = "1"
python -m pytest -q
ruff check src tests scripts examples
diffserve profile-memory --config configs/experiments/memory.yaml --run-dir runs/memory
diffserve calibrate --config configs/experiments/calibration.yaml --run-dir runs/pilot
diffserve benchmark --config configs/experiments/baseline.yaml --run-dir runs/tasks
diffserve report --run-dir runs/tasks
```

Choose a new directory for each run. The Windows suite passed **50 tests**, including both GPU cases, with four warnings. GitHub CI runs CPU-compatible tests. The GPU tests need both trained checkpoints. Raw files include unsuccessful results. Repeated observations of a single prompt are not new quality examples.

The [reproduction guide](docs/reproducibility.md) covers the exact upstream sampler, queue generator, separate AR controls, profiler and code experiment. Generated Python stays inside a WASI guest with a fresh store, fuel and memory limits. Do not run generated samples on the host.

## Paired arithmetic probe

Both Tiny-A2D checkpoints returned **0 exact answers out of 256** on a fresh set of two-digit sums. MDLM returned 184 empty strings and BD3LM returned 199. All 512 requests reached completion. The scorer compares the entire decoded response after trimming whitespace with the decimal answer. It retains special tokens that remain in the response and gives no partial credit for explanations. These results measure strict answer formatting and arithmetic together.

After installing this checkout and caching both checkpoints, choose a new output file. The second command needs only Python and rejects missing, duplicated or misordered cases.

```bash
python scripts/arithmetic_probe.py arithmetic.jsonl
python scripts/check_arithmetic.py arithmetic.jsonl
```

The run used an RTX 5050 Laptop GPU and the Windows pins. Seed 271828 samples distinct operand pairs without replacement. Both models see the same prompts in batches of four, with 32 output positions, 16 reference steps and block size 32. We did not check overlap with pretraining data.

## Repository guide

- [Source](src/diffusionserve/) includes the model contract, request state, runtime, selection, projection, memory, cache, scheduler and HTTP worker.
- [Configuration](configs/) contains model descriptions, workloads, executable sweeps and E00â€“E12 replay records.
- [Research](research/) contains the paper review, BibTeX, prior-art matrix and results. [The design notes](docs/architecture.md) explain lifecycle and batch compatibility.
- [Results](results/) contains raw and processed observations, an offline reader and static figures. Large weights, local environments, guest binaries and temporary checkouts are intentionally excluded.

## Contributing and citation

Start with [AGENTS.md](AGENTS.md), [both](PROJECT_SPEC.md) [specifications](docs/PROJECT_SPEC.md), and the [ledger](docs/implementation_status.md). Include a failing regression test for a correctness change and a matched control for a speed claim. Preserve the old raw data and identify every revision and device. The [small upstream test proposal](contrib/README.md) is local only.

Cite the software using [CITATION.cff](CITATION.cff) and include the Git SHA and experiment ID. Runtime code uses [Apache-2.0](LICENSE). Check [NOTICE](NOTICE) and the separate licenses for checkpoints, datasets and guest software.

## Checking partial CUDA projection chunks

Run `python -m pytest -q tests/test_projection.py` to compare chunked output with the dense head. The CUDA regression uses 4,099 logits in chunks of 257, leaving a partial final chunk. It checks chosen tokens separately from probability tolerances. Checkpoint parity is a separate GPU test in tests/test_engine.py.
