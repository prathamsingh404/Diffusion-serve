"""A single process owns CUDA. All workload text here must be public."""

import json
import random
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import psutil
import torch
import yaml

from .doctor import doctor
from .engine import generate
from .models import Adapter
from .profile import save
from .quality import check_split, choose, fit, frontier, validate
from .state import Options, Request


class AR:
    revision = "7ae557604adf67be50417f59c2c2f167def9a775"

    def __init__(self, coder=False):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = "Qwen/Qwen2.5-0.5B-Instruct"
        if coder:
            self.revision = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
            self.name = str(Path(".weights", self.revision))
        self.tok = AutoTokenizer.from_pretrained(
            self.name, revision=self.revision, trust_remote_code=False
        )
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                self.name,
                revision=self.revision,
                dtype=torch.bfloat16,
                use_safetensors=True,
                trust_remote_code=False,
            )
            .to("cuda")
            .eval()
        )
        self.weights = sum(
            p.numel() * p.element_size() for p in self.model.parameters()
        )

    @torch.inference_mode()
    def run(self, prompt, n):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        x = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
        ).to("cuda")
        out = self.model.generate(
            x,
            attention_mask=torch.ones_like(x),
            do_sample=False,
            max_new_tokens=n,
            use_cache=True,
        )
        ids = out[0, x.shape[1] :].tolist()
        text = self.tok.decode(ids).split(self.tok.eos_token)[0]
        torch.cuda.synchronize()
        return {
            "text": text,
            "output": ids,
            "ms": 1000 * (perf_counter() - start),
            "peak": torch.cuda.max_memory_allocated(),
            "actual": len(ids) - int(ids[-1] == self.tok.eos_token_id),
            "calls": len(ids),
            "tokens": x.shape[1],
            "status": "COMPLETED",
            "revision": self.revision,
        }


def evaluate(rows, table, cfg):
    results = []
    for case in sorted({r["case"] for r in rows}):
        group = [r for r in rows if r["case"] == case]
        item = group[0]
        for rule in ["reference", "global", "task", "conservative", "oracle"]:
            fallback = None
            if rule == "oracle":
                best = min(group, key=lambda r: (not r["correct"], r["ms"]))
                name = best["name"]
            elif rule == "reference":
                name = "reference"
            else:
                chosen, fallback = choose(
                    table,
                    item["revision"],
                    "*" if rule == "global" else item["task"],
                    item["tokens"],
                    item["length"],
                    7 * 2**30,
                    cfg["floor"],
                    0 if rule == "conservative" else 0.05,
                )
                name = chosen["name"] if chosen else "reference"
            cell = [r for r in group if r["name"] == name]
            results.append(
                {
                    "case": case,
                    "rule": rule,
                    "task": item["task"],
                    "choice": name,
                    "fallback": fallback,
                    "success": mean(int(r["correct"]) for r in cell),
                    "ms": mean(r["ms"] for r in cell),
                }
            )
    return results


def run(config, directory):
    cfg = yaml.safe_load(Path(config).read_text())
    root = Path(directory)
    data = yaml.safe_load(Path(cfg["dataset"]).read_text())
    check_split(data)
    root.mkdir(parents=True, exist_ok=False)
    seed = cfg["seed"]
    rng = random.Random(seed)
    torch.manual_seed(seed)
    power = psutil.sensors_battery()
    manifest = {
        "config": cfg,
        "dataset": data,
        "command": sys.argv,
        "hardware": doctor(),
        "plugged": power.power_plugged if power else None,
        "status": "running",
        "git": subprocess.run(
            ["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True
        ).stdout.strip(),
    }
    save(root / "manifest.json", manifest)
    ar = cfg["model"] in ("ar", "coder")
    try:
        start = perf_counter()
        a = AR(cfg["model"] == "coder") if ar else Adapter(cfg["model"])
        manifest.update(load_ms=(perf_counter() - start) * 1000, weights=a.weights)
        n = cfg["length"]

        def sample(case, name, settings):
            row = data[case]
            prompt = row["prompt"]
            if ar:
                result = a.run(prompt, n)
            else:
                o = Options(length=n, seed=seed, **settings)
                r = Request(prompt, o, row.get("suffix"), task=row["task"])
                generate(a, [r])
                result = {
                    "text": r.text,
                    "output": r.output,
                    "ms": (perf_counter() - r.arrival) * 1000,
                    "peak": r.metrics.get("peak", 0),
                    "actual": r.metrics.get("actual", 0),
                    "calls": r.metrics.get("calls", 0),
                    "tokens": len(r.ids),
                    "status": r.status,
                    "revision": a.spec.revision,
                    "options": asdict(o),
                    "metrics": r.metrics,
                    "reason": r.reason,
                }
            result.update(validate(row["task"], result["text"], row["expected"]))
            if result["status"] != "COMPLETED":
                result["correct"] = False
            return dict(
                result,
                name=name,
                case=case,
                split=row["split"],
                task=row["task"],
                length=n,
            )

        policies = cfg["policies"]
        warm = next(i for i, r in enumerate(data) if r["split"] == "development")
        save(root / "cold.json", sample(warm, *next(iter(policies.items()))))
        table = []
        for split in (
            ["test"] if ar or cfg.get("evaluation_only") else ["calibration", "test"]
        ):
            rows = []
            with (root / (split + ".jsonl")).open("x") as f:
                for rep in range(cfg["repeats"]):
                    cells = [
                        (i, name, p)
                        for i, r in enumerate(data)
                        if r["split"] == split
                        for name, p in policies.items()
                    ]
                    rng.shuffle(cells)
                    for i, name, p in cells:
                        result = dict(sample(i, name, p), rep=rep)
                        rows.append(result)
                        print(json.dumps(result, allow_nan=False), file=f, flush=True)
            if split == "calibration":
                table = fit(rows) + fit(rows, True)
                save(root / "table.json", table)
                save(
                    root / "frontiers.json",
                    {
                        task: frontier([p for p in table if p["task"] == task])
                        for task in sorted({p["task"] for p in table})
                    },
                )
            elif table:
                save(root / "selection.json", evaluate(rows, table, cfg))
        manifest["status"] = "completed"
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        save(root / "manifest.json", manifest)
    return str(root)
