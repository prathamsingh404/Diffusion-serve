import argparse
import json
from pathlib import Path
from uuid import uuid4

from .doctor import doctor
from .engine import generate
from .memory import Guard
from .models import REGISTRY, Adapter, Synthetic, resolve
from .quality import select_options
from .state import Options, Request
from .telemetry import export, replay, summary


def parser():
    p = argparse.ArgumentParser(prog="diffserve")
    commands = p.add_subparsers(dest="cmd", required=True)
    commands.add_parser("doctor")
    models = commands.add_parser("models")
    models.add_argument("action", choices=["list", "inspect"])
    models.add_argument("--model", default="tiny-a2d-mdlm")
    for name in ("generate", "trace", "serve"):
        q = commands.add_parser(name)
        q.add_argument("--model", default="tiny-a2d-mdlm")
        q.add_argument("--budget", type=float, default=7, help="software limit in GiB")
        q.add_argument("--table", type=Path)
        if name == "serve":
            q.add_argument("--port", type=int, default=8000)
            continue
        q.add_argument("--prompt", required=True)
        q.add_argument("--suffix")
        q.add_argument("--max-new-tokens", type=int, default=32)
        q.add_argument("--steps", type=int, default=32)
        q.add_argument("--seed", type=int, default=42)
        q.add_argument("--block", type=int, default=32)
        q.add_argument("--policy", default="reference")
        q.add_argument("--task", default="completion")
        q.add_argument("--quality", type=float, default=0.5)
        q.add_argument("--projection", default="dense")
        q.add_argument("--cache", default="upstream")
        q.add_argument("--refresh", type=int, default=4)
        q.add_argument("--threshold", type=float, default=0.9)
        q.add_argument("--out", default="trace.jsonl")
        q.add_argument("--profiles", type=Path)
    commands.add_parser("replay").add_argument("file")
    for name in ("profile-memory", "calibrate", "benchmark", "report"):
        q = commands.add_parser(name)
        if name != "report":
            q.add_argument("--config", required=True)
        q.add_argument("--run-dir", required=name == "report")
    return p


def dispatch(d):
    if d.cmd == "doctor":
        return doctor()
    if d.cmd == "models":
        return list(REGISTRY) if d.action == "list" else resolve(d.model).describe()
    if d.cmd == "replay":
        for line in replay(d.file):
            print(line)
        return None
    if d.cmd == "report":
        from .report import summarize

        return summarize(Path(d.run_dir))
    if d.cmd in ("profile-memory", "calibrate", "benchmark"):
        from .bench import run
        from .profile import sweep

        root = d.run_dir or "runs/" + uuid4().hex
        result = (sweep if d.cmd == "profile-memory" else run)(d.config, root)
        return {"directory": root, "result": result}
    table = json.loads(d.table.read_text()) if d.table else []
    a = Synthetic() if d.model == "synthetic" and d.cmd != "serve" else Adapter(d.model)
    if d.cmd == "serve":
        import uvicorn

        from .service import create_app

        uvicorn.run(
            create_app(a, d.model, budget=d.budget, table=table),
            host="127.0.0.1",
            port=d.port,
            access_log=False,
        )
        return None
    guard = Guard(
        d.budget, profiles=json.loads(d.profiles.read_text()) if d.profiles else []
    )
    options = Options(
        d.max_new_tokens,
        d.steps,
        d.block,
        d.policy,
        d.seed,
        "detailed" if d.cmd == "trace" else "request",
        threshold=d.threshold,
        projection=d.projection,
        cache=d.cache,
        refresh=d.refresh,
    )
    opts, fallback = select_options(
        a, d.prompt, options, d.task, table, guard.budget, d.quality
    )
    r = Request(d.prompt, opts, d.suffix, task=d.task)
    generate(a, [r], guard)
    if d.cmd == "trace":
        export(r, d.out)
    return dict(
        summary(r),
        output=r.text,
        ids=r.output,
        requested_policy=d.policy,
        fallback=fallback,
        device=a.spec.device,
    )


def main():
    p = parser()
    try:
        result = dispatch(p.parse_args())
    except (
        ValueError,
        RuntimeError,
        KeyError,
        OSError,
        ImportError,
        FloatingPointError,
    ) as e:
        p.error(str(e))
    if result is not None:
        print(json.dumps(result, indent=2, allow_nan=False))
        if (
            isinstance(result, dict)
            and result.get("status", "COMPLETED") != "COMPLETED"
        ):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
