"""Verify every arithmetic probe row against the deterministic prompt manifest."""

import argparse
import json
from pathlib import Path

from arithmetic_probe import cases


def summarize(path):
    prompts = cases()
    if len(set(prompts)) != 256:
        raise ValueError("Expected 256 unique prompts")
    rows = path.read_text(encoding="utf8").splitlines()
    if len(rows) != 2 * len(prompts):
        raise ValueError("Incomplete or extra results")
    stats = {}
    for i, model in enumerate(("mdlm", "bd3lm")):
        exact = empty = 0
        for j, (prompt, expected) in enumerate(prompts):
            r = json.loads(rows[i * len(prompts) + j])
            if (r["model"], r["prompt"], r["expected"]) != (model, prompt, expected):
                raise ValueError(f"Wrong model, prompt or answer at {model} row {j}")
            if not isinstance(r["output"], str):
                raise ValueError("Missing model output")
            exact += r["output"] == expected
            empty += not r["output"]
        stats[model] = dict(count=len(prompts), exact=exact, empty=empty)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    print(json.dumps(summarize(parser.parse_args().input), indent=2))
