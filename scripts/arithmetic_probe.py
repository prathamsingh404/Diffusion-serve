"""Paired exact-answer probe on fixed two-digit sums. Run from the repo root."""

import argparse
import gc
import json
import random
from pathlib import Path


def cases():
    pool = [(a, b) for a in range(10, 100) for b in range(a + 1, 100)]
    return [
        (f"Answer only with a number. What is {a} + {b}?", str(a + b))
        for a, b in random.Random(271828).sample(pool, 256)
    ]


def main():
    import torch

    from diffusionserve.engine import generate
    from diffusionserve.models import Adapter
    from diffusionserve.state import Options, Request

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prompts = cases()
    with args.output.open("x", encoding="utf8") as f:
        for arch in ["mdlm", "bd3lm"]:
            model = Adapter("tiny-a2d-" + arch)
            correct = 0
            for start in range(0, len(prompts), 4):
                group = prompts[start : start + 4]
                batch = [Request(p, Options(32, 16, 32)) for p, _ in group]
                generate(model, batch)
                for (prompt, expected), r in zip(group, batch, strict=True):
                    if r.status != "COMPLETED":
                        raise RuntimeError(f"{arch} {start}: {r.status} {r.error}")
                    output = r.text.strip()
                    correct += output == expected
                    print(
                        json.dumps(
                            dict(
                                model=arch,
                                prompt=prompt,
                                expected=expected,
                                output=output,
                            )
                        ),
                        file=f,
                        flush=True,
                    )
            print(arch, correct, len(prompts), flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
