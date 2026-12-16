"""Offline policy selection. No model or CUDA device required."""

import json
from pathlib import Path

from diffusionserve.models import REGISTRY
from diffusionserve.quality import choose

table = json.loads(Path("results/raw/pilot/table.json").read_text())
for task in ("qa", "json"):
    choice, reason = choose(
        table, REGISTRY["tiny-a2d-mdlm"].revision, task, 43, 16, 6 * 2**30, 0.5
    )
    print(task, choice["name"] if choice else reason)
