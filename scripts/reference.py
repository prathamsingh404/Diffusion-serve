"""Execute unmodified dLLM modules from a pinned git object, without training imports."""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

REV = "ca176752fbceec49c6b4777a2c18ae88e4eb10ed"
PIN = {
    "mdlm": "a284e895a6248256baf2f60502e54aba61b24c1a",
    "bd3lm": "4bcf3a00ba6ec28d9cf9c3ebc4a5a5dc01c6023c",
}
PROMPTS = [
    "Lily runs 12 km/h for 4 hours. How far in 8 hours?",
    "Please write an educational python function.",
    "Return only JSON with key x and value 2.",
]


def upstream(root):
    for mod in (
        ["core/samplers/" + m for m in ["base", "utils", "mdlm", "bd3lm"]]
        + ["core/schedulers/" + m for m in ["__init__", "alpha", "kappa"]]
        + ["pipelines/a2d/models/qwen2/modeling_qwen2"]
    ):
        file = "dllm/" + mod + ".py"
        target = root / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(
            subprocess.check_output(
                ["git", "-C", ".upstream/dllm", "show", REV + ":" + file]
            )
        )
    (root / "dllm/__init__.py").touch()
    sys.path.insert(0, str(root))


def run(arch, location, n=32, steps=16, block=32, untied=False):
    from dllm.core.samplers.bd3lm import BD3LMSampler
    from dllm.core.samplers.mdlm import MDLMSampler
    from dllm.pipelines.a2d.models.qwen2.modeling_qwen2 import A2DQwen2LMHeadModel
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    name = f"dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-{arch}-v0.1"
    path = location or snapshot_download(
        name,
        revision=PIN[arch],
        allow_patterns=["*.json", "*.jinja", "*.txt", "model.safetensors"],
    )
    torch.manual_seed(42)
    model = (
        A2DQwen2LMHeadModel.from_pretrained(
            path,
            dtype=torch.bfloat16,
            use_safetensors=True,
            tie_word_embeddings=not untied,
        )
        .to("cuda")
        .eval()
    )
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    tok.add_special_tokens({"mask_token": "<|mask|>"})
    sampler = (MDLMSampler if arch == "mdlm" else BD3LMSampler)(
        model=model, tokenizer=tok
    )
    settings = {
        "steps": steps,
        "max_new_tokens": n,
        "block_size": block,
        "temperature": 0.0,
        "remasking": "low_confidence",
        "right_shift_logits": False,
    }
    data = {
        "model": name,
        "revision": PIN[arch],
        "tokenizer_revision": PIN[arch],
        "source": REV,
        "seed": 42,
        "config": json.loads((Path(path) / "config.json").read_text()),
        "untied": untied,
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": torch.cuda.get_device_name(),
        "precision": str(model.dtype),
        "settings": settings,
        "rows": [],
    }
    for prompt in PROMPTS:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        out = sampler.sample([ids], return_dict=True, **settings)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
        output = out.sequences[
            0, len(out.histories[0][0]) if arch == "bd3lm" else len(ids) :
        ].tolist()
        text = tok.decode(output).split(tok.eos_token)[0]
        print(prompt, text, ms, data["parameters"], flush=True)
        data["rows"].append(
            {
                "prompt": prompt,
                "input": ids,
                "output": output,
                "text": text,
                "ms": ms,
                "peak": torch.cuda.max_memory_allocated(),
                "history": [x[0].tolist() for x in out.histories],
            }
        )
        del out
    Path("results").mkdir(exist_ok=True)
    suffix = ("-untied" if untied else "") + ("-full" if n == 128 else "")
    Path(f"results/reference-{arch}{suffix}.json").write_text(
        json.dumps(data, indent=1)
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        upstream(Path(tmp))
        run(
            sys.argv[1],
            sys.argv[2] if len(sys.argv) > 2 else None,
            untied="--untied" in sys.argv,
        )
