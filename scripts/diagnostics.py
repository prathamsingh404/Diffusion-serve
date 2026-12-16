"""Real CUDA head microbenchmark and BD3 multiblock comparison."""

import random
import tempfile
from pathlib import Path

import torch
from reference import PIN, PROMPTS, upstream

from diffusionserve.engine import generate
from diffusionserve.models import Adapter, attention
from diffusionserve.profile import save
from diffusionserve.projection import reduce_head
from diffusionserve.state import Options, Request


@torch.inference_mode()
def head():
    a = Adapter()
    cuda = torch.cuda
    rows = []
    modes = ["dense", "stable", "chunked", "selective", "hybrid"]
    rng = random.Random(42)
    for n in (8, 64, 128):
        ids = (
            a.encode(
                "Consider the following instructions. " * 45
                + "Write a Python addition function."
            )
            + [a.spec.mask] * n
        )
        x = torch.tensor([ids], device="cuda")
        masked = x == a.spec.mask
        mask, pos = attention(torch.ones_like(masked), 0, a.dtype)
        h = a.forward(x, mask, pos).last_hidden_state
        ref = reduce_head(a, h, masked, Options())
        for rep in range(-1, 3):
            rng.shuffle(modes)
            for mode in modes:
                o = Options(projection=mode)
                cuda.synchronize()
                cuda.reset_peak_memory_stats()
                before = cuda.memory_allocated()
                start, end = (
                    cuda.Event(enable_timing=True),
                    cuda.Event(enable_timing=True),
                )
                start.record()
                vals = reduce_head(a, h, masked, o)
                end.record()
                end.synchronize()
                peak = cuda.max_memory_allocated() - before
                rows.append(
                    dict(
                        revision=a.spec.revision,
                        rep=rep,
                        active=n,
                        tokens=len(ids),
                        mode=mode,
                        ms=start.elapsed_time(end),
                        increment=peak,
                        mismatches=int((vals[0][masked] != ref[0][masked]).sum()),
                        confidence_error=float(
                            (vals[1][masked].float() - ref[1][masked].float())
                            .abs()
                            .max()
                        ),
                    )
                )
                del vals
    save("results/head.json", rows)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        reduce_head(a, h, masked, Options())
        cuda.synchronize()
    Path("results/profile.txt").write_text(
        prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=18)
    )
    a.release()


@torch.inference_mode()
def multiblock():
    from dllm.core.samplers.bd3lm import BD3LMSampler
    from dllm.pipelines.a2d.models.qwen2.modeling_qwen2 import A2DQwen2LMHeadModel

    a = Adapter("tiny-a2d-bd3lm")
    model = (
        A2DQwen2LMHeadModel.from_pretrained(
            Path(".weights", PIN["bd3lm"]), dtype=torch.bfloat16, use_safetensors=True
        )
        .to("cuda")
        .eval()
    )
    sampler = BD3LMSampler(model=model, tokenizer=a.tok)
    r = Request(PROMPTS[1], Options(56, 12, trace="detailed"))
    generate(a, [r])
    ref = sampler.sample(
        [r.ids], steps=12, block_size=32, max_new_tokens=56, return_dict=True
    )
    states = [t["canvas"] for t in r.trace]
    expected = [t[0].tolist() for t in ref.histories[1:]]
    save(
        "results/multiblock.json",
        dict(
            input=r.ids,
            states=states,
            expected=expected,
            match=states == expected,
            metrics=r.metrics,
        ),
    )
    assert states == expected


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        upstream(Path(tmp))
        multiblock()
        head()
