"""Run from repo root after python scripts/fetch.py mdlm."""

from diffusionserve.engine import generate
from diffusionserve.memory import Guard
from diffusionserve.models import Adapter
from diffusionserve.state import Options, Request
from diffusionserve.telemetry import export

a = Adapter()
opt = Options(length=32, steps=16, trace="detailed")
r = Request("Write a short Python function.", opt)
generate(a, [r], Guard(6))
print(r.status, r.text, r.metrics)
export(r, "example.jsonl")
