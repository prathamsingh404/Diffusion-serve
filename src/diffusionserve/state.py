import math
from dataclasses import dataclass, field
from threading import Event
from time import perf_counter
from uuid import uuid4

import torch

EDGES = {
    "QUEUED": {"ADMITTED", "REJECTED"},
    "ADMITTED": {"INITIALIZED"},
    "INITIALIZED": {"DENOISING"},
    "DENOISING": {"VALIDATING", "INCOMPLETE"},
    "VALIDATING": {"COMPLETED"},
}


@dataclass(frozen=True)
class Options:
    length: int = 32
    steps: int = 32
    block: int = 32
    policy: str = "reference"
    seed: int = 42
    trace: str = "request"

    threshold: float = 0.9
    window: int = 2

    projection: str = "dense"
    chunk: int = 16384

    cache: str = "upstream"
    refresh: int = 4

    def validate(self, s):
        if (
            self.refresh < 1
            or self.cache
            not in ("upstream", "none", "exact" if s.block else "approximate")
            or (s.device == "cpu" and self.cache not in ("none", "upstream"))
        ):
            raise ValueError("unsupported cache")
        if (
            self.projection not in ("dense", "stable", "selective", "chunked", "hybrid")
            or self.chunk < 1
        ):
            raise ValueError("unsupported projection")
        if self.policy == "entropy" and self.projection not in ("dense", "selective"):
            raise ValueError("entropy requires complete distributions")
        if not 0 <= self.threshold <= 1 or self.window < 1:
            raise ValueError("invalid policy parameter")
        if self.policy == "adaptive" and not s.block:
            raise ValueError("requires block architecture")
        if not (
            0 < self.length <= s.context
            and 0 < self.steps <= s.context
            and 0 < self.block <= s.context
        ):
            raise ValueError("length, steps or block outside supported range")
        if s.block and self.block != 32:
            raise ValueError("verified BD3 block size is 32")
        if self.trace not in (
            "off",
            "request",
            "step",
            "detailed",
        ) or self.policy not in (
            "reference",
            "fixed",
            "rank",
            "threshold",
            "stability",
            "entropy",
            "adaptive",
        ):
            raise ValueError("unsupported mode")


@dataclass
class Request:
    prompt: str
    options: Options = field(default_factory=Options)
    suffix: str | None = None
    id: str = field(default_factory=lambda: uuid4().hex)
    arrival: float = field(default_factory=perf_counter)
    deadline: float = math.inf
    task: str = "completion"
    priority: int = 0
    cancel: Event = field(default_factory=Event)
    status: str = "QUEUED"
    error: str | None = None
    metrics: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)
    ids: list = field(default_factory=list)
    tail: list = field(default_factory=list)
    output: list = field(default_factory=list)
    text: str = ""
    reason: str = ""
    step: int = 0
    block: int = 0

    def move(self, target):
        if self.status not in EDGES or target not in EDGES[self.status] | {
            "FAILED",
            "CANCELLED",
        }:
            raise ValueError(f"invalid transition {self.status} -> {target}")
        self.status = target

    def check(self):
        if self.cancel.is_set() or perf_counter() >= self.deadline:
            self.reason = "cancelled" if self.cancel.is_set() else "timeout"
            self.move("CANCELLED")
            return False
        return True

    def prepare(self, a):
        t = perf_counter()
        s = a.spec
        self.options.validate(s)
        if not self.prompt.strip():
            raise ValueError("empty prompt")
        if self.suffix is not None and (s.block or not self.suffix):
            raise ValueError("unsupported infill")
        self.ids = a.encode(self.prompt, self.suffix is not None)
        self.tail = a.encode(self.suffix, True) if self.suffix else []
        if s.mask in self.ids + self.tail or (s.block and s.pad in self.ids):
            raise ValueError("reserved token in prompt")
        size = len(self.ids)
        if s.block:
            size = math.ceil(size / self.options.block) * self.options.block
        if size + len(self.tail) + self.options.length > s.context:
            raise ValueError("context overflow")
        self.rng = torch.Generator(device=s.device).manual_seed(self.options.seed)
        self.metrics.update(
            tokenization_ms=(perf_counter() - t) * 1000,
            prompt_tokens=len(self.ids),
            revision=s.revision,
            requested=self.options.length,
        )


def transfers(width, steps):
    """Recreate upstream float32 schedule, then float64 nearest-even counts."""
    import numpy as np

    for t in range(steps, 0, -1):
        ratio = float(
            np.float32(1 - (np.float32(1) - np.float32((t - 1) / steps)))
            / np.float32(1 - (np.float32(1) - np.float32(t / steps)))
        )
        k = round(width * (1 - ratio))
        if k:
            yield k
            width -= k
