"""Run a bounded sweep in a disposable CUDA process and retain every attempted shape."""

import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from .memory import GiB, Guard, predict


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)


def worker(cfg, root):
    from .engine import generate
    from .models import Adapter
    from .state import Options, Request

    a = Adapter(cfg["model"])
    guard = Guard(cfg["budget"])
    generate(a, [Request("warmup", Options(8, 2))], guard)
    for target, n, b in itertools.product(
        cfg["sequence"], cfg["generation"], cfg["batch"]
    ):
        base = len(a.encode(" a" * 4)) - 4
        if target <= n + base:
            continue
        prompt = " a" * (target - n - base)
        for rep in range(cfg["repeats"]):
            cell = {
                "revision": a.spec.revision,
                "target": target,
                "length": n,
                "batch": b,
                "rep": rep,
            }
            path = root / f"{target}-{n}-{b}-{rep}.json"
            save(path, dict(cell, status="started"))
            r = generate(
                a,
                [Request(prompt, Options(n, cfg["steps"], block=n)) for _ in range(b)],
                guard,
            )[0]
            m = r.metrics
            cell.update(m, status=r.status, reason=r.reason)
            if "peak" in m:
                cell.update(increment=m["peak"] - m["before"]["allocated"])
            save(path, cell)
            if r.status == "FAILED":
                raise RuntimeError(r.reason)


def analyze(root, cfg):
    rows = [json.loads(p.read_text()) for p in root.glob("*-*-*-*.json")]
    valid = [r for r in rows if "increment" in r and r["status"] == "COMPLETED"]
    train = [r for r in valid if r["target"] not in cfg["heldout"]]
    test = [r for r in valid if r["target"] in cfg["heldout"]]
    report = {
        "attempts": len(rows),
        "completed": len(valid),
        "rejected": sum(r["status"] == "REJECTED" for r in rows),
        "heldout": len(test),
    }
    for mode in ["analytic", "nearest", "conservative"]:
        if not train or not test:
            break
        err = np.array(
            [
                predict(
                    train, r["batch"], r["total"], sum(r["estimate"].values()), mode
                )
                - r["increment"]
                for r in test
            ]
        )
        report[mode] = {
            "mae": float(abs(err).mean()),
            "relative": float(
                np.mean(abs(err) / np.maximum(1, [r["increment"] for r in test]))
            ),
            "worst_under": int(max(0, -err.min())),
            "p95_under": float(np.percentile(np.maximum(-err, 0), 95)),
        }
    trials = []
    for budget in cfg["limits"]:
        for mode in ["none", "fixed", "analytic", "conservative"]:
            pairs = []
            for r in test:
                live = r["before"]["allocated"]
                safe = r["peak"] <= budget * GiB
                if mode == "none":
                    admit = True
                elif mode == "fixed":
                    admit = r["batch"] * r["total"] <= 1024
                else:
                    admit = (
                        live
                        + predict(train, r["batch"], r["total"], r["predicted"], mode)
                        + 0.35 * GiB
                        <= budget * GiB
                    )
                pairs.append((admit, safe))
            trials.append(
                {
                    "mode": mode,
                    "budget": budget,
                    "admitted": sum(a for a, s in pairs),
                    "false_safe": sum(a and not s for a, s in pairs),
                    "false_reject": sum(not a and s for a, s in pairs),
                }
            )
    report["offline_budget_replay"] = trials
    save(root / "profiles.json", train)
    save(root / "analysis.json", report)
    return report


def sweep(config, root):
    cfg = yaml.safe_load(Path(config).read_text())
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    save(root / "manifest.json", {"config": cfg, "status": "running"})
    try:
        subprocess.run(
            [sys.executable, "-m", "diffusionserve.profile", str(config), str(root)],
            timeout=cfg["timeout"],
            check=True,
        )
    except (subprocess.SubprocessError, OSError) as e:
        save(root / "failure.json", {"error": str(e)})
        raise
    finally:
        analyze(root, cfg)
    save(root / "manifest.json", {"config": cfg, "status": "completed"})
    return analyze(root, cfg)


if __name__ == "__main__":
    worker(yaml.safe_load(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
