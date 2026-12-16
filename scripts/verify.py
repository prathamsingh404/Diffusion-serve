"""Check MDLM native infilling, batching, full schedule and head/cache errors."""

import tempfile
from pathlib import Path

import torch
from reference import PIN, PROMPTS, REV, upstream

from diffusionserve.cache import Prefix
from diffusionserve.engine import generate
from diffusionserve.models import Adapter, attention
from diffusionserve.profile import save
from diffusionserve.projection import chunked
from diffusionserve.state import Options, Request
from diffusionserve.telemetry import export


@torch.inference_mode()
def verify(root):
    upstream(root)
    from dllm.core.samplers.mdlm import MDLMSampler, MDLMSamplerConfig
    from dllm.pipelines.a2d.models.qwen2.modeling_qwen2 import A2DQwen2LMHeadModel

    a = Adapter()
    path = Path(".weights", PIN["mdlm"])
    model = (
        A2DQwen2LMHeadModel.from_pretrained(
            path, dtype=torch.bfloat16, use_safetensors=True
        )
        .to("cuda")
        .eval()
    )
    sampler = MDLMSampler(model=model, tokenizer=a.tok)
    report = {"source": REV, "revision": a.spec.revision}
    r = Request(
        "def square(x):\n    return ",
        Options(8, 4, 128, trace="detailed"),
        "\nassert square(3)==9",
    )
    generate(a, [r])
    inp = r.ids + [a.spec.mask] * 8 + r.tail
    cfg = MDLMSamplerConfig(steps=4, block_size=128, max_new_tokens=8)
    ref = sampler.infill([inp], cfg, return_dict=True)
    report["infill"] = {
        "equal": [h[0].tolist() for h in ref.histories[1:]]
        == [h["canvas"] for h in r.trace],
        "input": inp,
        "output": r.output,
    }
    export(r, "results/infill.jsonl")
    rs = [Request(p, Options(8, 4, 32)) for p in PROMPTS[:2]]
    generate(a, rs)
    expected = sampler.sample(
        [r.ids for r in rs], steps=4, block_size=32, max_new_tokens=8
    )
    report["batch"] = [
        r.output == expected[i, len(r.ids) : len(r.ids) + 8].tolist()
        for i, r in enumerate(rs)
    ]
    x = torch.tensor([inp], device="cuda")
    mask, pos = attention(torch.ones_like(x, dtype=torch.bool), 0, a.dtype)
    prefix = Prefix(Options(cache="approximate"), len(r.ids))
    prefix.forward(a, x, mask, pos)
    x[0, len(r.ids)] = r.output[0]
    h = a.forward(x, mask, pos).last_hidden_state
    approx, cut, _ = prefix.forward(a, x, mask, pos)
    z = a.project(h)
    diff = a.project(approx).float() - z[:, cut:].float()
    ids, p, _ = chunked(a.model.lm_head, h, 16384)
    dense = z.float().softmax(-1).amax(-1)
    report.update(
        chunk_probability_max_error=float((p - dense).abs().max()),
        argmax_disagreements=int((ids != z.argmax(-1)).sum()),
        positions=ids.numel(),
        cache_max_delta=float(diff.abs().max()),
        cache_mean_delta=float(diff.abs().mean()),
        cache_argmax_changes=int(
            (a.project(approx).argmax(-1) != z[:, cut:].argmax(-1)).sum()
        ),
    )
    save("results/checks.json", report)
    del model, sampler, ref
    # Full default dLLM schedule as a distinct reference experiment.
    from reference import run

    run("mdlm", path, n=128, steps=128)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(tmp))
