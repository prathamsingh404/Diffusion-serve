"""Explicit Tiny-A2D support. Use Transformers' decoder with supplied attention maps."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import yaml


@dataclass(frozen=True)
class Spec:
    arch: str
    revision: str
    mask: int = 151665
    eos: int = 151645
    pad: int = 151643
    context: int = 32768
    vocab: int = 151936
    device: str = "cuda"
    precision: str = "bfloat16"

    @property
    def block(self):
        return self.arch == "bd3lm"

    def describe(self):
        name = f"dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-{self.arch}-v0.1"
        return {
            **asdict(self),
            "model": name,
            "tokenizer": name,
            "sampler": "reference",
            "attention": "block-causal" if self.block else "bidirectional",
            "full_sequence": not self.block,
            "block_diffusion": self.block,
            "infilling": not self.block,
            "steps": True,
            "block_sizes": [32] if self.block else "positive",
            "exact_cache": self.block,
            "approximate_cache": not self.block,
            "variable_length": self.block,
            "batch": True,
            "hidden_states": True,
            "selective": True,
        }


REGISTRY = {
    "tiny-a2d-mdlm": Spec("mdlm", "a284e895a6248256baf2f60502e54aba61b24c1a"),
    "tiny-a2d-bd3lm": Spec("bd3lm", "4bcf3a00ba6ec28d9cf9c3ebc4a5a5dc01c6023c"),
}


def resolve(key):
    if key in REGISTRY:
        return REGISTRY[key]
    path = Path(key)
    if path.suffix == ".yaml":
        cfg = yaml.safe_load(path.read_text())
        spec = REGISTRY[cfg.pop("key")]
        if cfg == spec.describe():
            return spec
    raise ValueError("unknown model or unsupported configuration")


def validate(tok, spec):
    for name in ("mask", "eos", "pad"):
        if getattr(tok, name + "_token_id", None) != getattr(spec, name):
            raise ValueError(f"invalid {name} token")


def attention(valid, block, dtype):
    b, t = valid.shape
    idx = torch.arange(t, device=valid.device)
    if not block:
        pad = ~valid[:, None, None, :].expand(b, 1, t, t)
        return torch.zeros_like(pad, dtype=dtype).masked_fill_(
            pad, torch.finfo(dtype).min
        ), idx[None, :]
    group = idx // block
    mask = (group[:, None] >= group[None, :]) & valid[:, :, None] & valid[:, None, :]
    return mask[:, None], (valid.long().cumsum(-1) - 1).masked_fill(~valid, 0)


class Adapter:
    def __init__(self, key="tiny-a2d-mdlm"):
        from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

        self.spec = s = resolve(key)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for trained model")
        path = Path(".weights", s.revision)
        if not (path / "model.safetensors").exists():
            raise FileNotFoundError(f"Run python scripts/fetch.py {s.arch}")
        cfg = json.loads((path / "config.json").read_text())
        if (
            cfg.pop("model_type") != "a2d-qwen2"
            or set(cfg["layer_types"]) != {"full_attention"}
            or cfg["vocab_size"] != s.vocab
        ):
            raise ValueError("unsupported model")
        cfg.pop("auto_map", None)
        self.tok = AutoTokenizer.from_pretrained(
            path, trust_remote_code=False, local_files_only=True
        )
        validate(self.tok, s)
        self.dtype = getattr(torch, s.precision)
        self.model = (
            Qwen2ForCausalLM.from_pretrained(
                path,
                config=Qwen2Config.from_dict(cfg),
                dtype=self.dtype,
                attn_implementation="sdpa",
                use_safetensors=True,
                local_files_only=True,
            )
            .to(s.device)
            .eval()
        )
        self.weights = sum(
            p.numel() * p.element_size() for p in self.model.parameters()
        )

    def encode(self, text, raw=False):
        if raw:
            return self.tok.encode(text, add_special_tokens=False)
        return self.tok.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )

    def decode(self, ids):
        return self.tok.decode(ids)

    def forward(self, x, mask, pos, past=None, cache=False):
        return self.model.model(
            x,
            attention_mask={"full_attention": mask},
            position_ids=pos,
            past_key_values=past,
            use_cache=cache,
        )

    def project(self, h):
        return self.model.lm_head(h)

    def release(self):
        self.model = None


class Synthetic:
    """CPU test fixture with position-dependent logits. Never a benchmark target."""

    spec = Spec("mdlm", "fixture", 0, 1, 2, 128, 32, "cpu", "float32")
    weights = 0
    dtype = torch.float32

    def encode(self, text, raw=False):
        return [3 + ord(c) % 29 for c in text]

    def decode(self, ids):
        return "".join(chr(65 + i % 26) for i in ids)

    def forward(self, x, mask, pos, past=None, cache=False):
        from types import SimpleNamespace

        return SimpleNamespace(
            last_hidden_state=torch.nn.functional.one_hot(
                (pos.expand_as(x) % 29) + 3, 32
            ).float()
            * 5
        )

    def project(self, h):
        return h
