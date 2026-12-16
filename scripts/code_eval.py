"""Small greedy HumanEval experiment. Guest never inherits host resources."""

import gzip
import hashlib
import json
import re
import secrets
import sys
from pathlib import Path

import requests
import wasmtime as wasm
import yaml

from diffusionserve.profile import save


def asset(filename, url, digest):
    p = Path(".weights", filename)
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        p.write_bytes(response.content)
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError("asset digest mismatch")
    return p


class Guest:
    def __init__(self, cfg):
        path = asset(
            "python.wasm",
            "https://github.com/vmware-labs/webassembly-language-runtimes/releases/download/python/3.12.0%2B20231211-040d5a6/python-3.12.0.wasm",
            "e5dc5a398b07b54ea8fdb503bf68fb583d533f10ec3f930963e02b9505f7a763",
        )
        config = wasm.Config()
        config.consume_fuel = True
        self.engine = wasm.Engine(config)
        self.module = wasm.Module.from_file(self.engine, str(path))
        self.cfg = cfg

    def test(self, code, tests, diagnostic=False):
        marker = secrets.token_hex(16)
        output = bytearray()

        def collect(chunk):
            if len(output) + len(chunk) > 4096:
                return -1
            output.extend(chunk)
            return len(chunk)

        with wasm.Store(self.engine) as store:
            store.set_limits(memory_size=self.cfg["memory"])
            store.set_fuel(self.cfg["fuel"])
            wasi = wasm.WasiConfig()
            wasi.argv = [
                "python",
                "-I",
                "-S",
                "-c",
                code + "\n" + tests + '\nprint("' + marker + '")',
            ]
            wasi.stdout_custom = collect
            if diagnostic:
                wasi.stderr_custom = collect
            store.set_wasi(wasi)
            with wasm.Linker(self.engine) as linker:
                linker.define_wasi()
                try:
                    obj = linker.instantiate(store, self.module)
                    obj.exports(store)["_start"](store)
                except wasm.Trap as e:
                    return "timeout" if "fuel" in str(e) else "trap"
                except wasm.ExitTrap as e:
                    if e.code != 0:
                        if diagnostic:
                            print(output.decode(errors="replace")[:800])
                        return "failed"
            return "passed" if output.strip().endswith(marker.encode()) else "failed"


def main():
    from diffusionserve.engine import generate
    from diffusionserve.models import Adapter
    from diffusionserve.state import Options, Request

    cfg = yaml.safe_load(Path("configs/experiments/code.yaml").read_text())
    tasks = asset(
        "tasks.gz",
        "https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz",
        "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
    )
    with gzip.open(tasks, "rt") as f:
        items = [json.loads(x) for x in f]
    guest = Guest(cfg)
    assert guest.test("x=3", "assert x==3") == "passed"
    assert guest.test("x=4", "assert x==3") == "failed"
    assert guest.test("while True: pass", "") == "timeout"
    print("Guest controls passed", flush=True)
    if "--smoke" in sys.argv:
        return
    a = Adapter(cfg["model"])
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    for i in cfg["ids"]:
        t = items[i]
        tests = t["test"] + "\ncheck(" + t["entry_point"] + ")"
        control = guest.test(t["prompt"] + t["canonical_solution"], tests, True)
        if control != "passed":
            raise RuntimeError(f"canonical {i} {control}")
        if (root / f"{i}.json").exists():
            continue
        r = Request(
            "Write the complete Python function below. Output only the Python code.\n"
            + t["prompt"],
            Options(cfg["length"], cfg["steps"], seed=cfg["seed"]),
        )
        generate(a, [r])
        match = re.search(r"```(?:python|py)?\s*\n(.*?)(?:```|$)", r.text, re.DOTALL)
        code = (match[1] if match else r.text).strip()
        outcome = guest.test(code, tests) if r.status == "COMPLETED" else r.status
        save(
            root / f"{i}.json",
            {
                "id": t["task_id"],
                "outcome": outcome,
                "raw": r.text,
                "code": code,
                "metrics": r.metrics,
                "settings": cfg,
            },
        )
        print(i, outcome, flush=True)


if __name__ == "__main__":
    main()
