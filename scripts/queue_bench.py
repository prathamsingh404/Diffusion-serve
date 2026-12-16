"""Real wall-clock arrival replay. Prompts are fixed across scheduler modes."""

import random
import sys
import time
from pathlib import Path

import yaml

from diffusionserve.models import Adapter
from diffusionserve.profile import save
from diffusionserve.scheduler import Scheduler, arrivals


def trial(a, cfg, mode, rate, burst, rep):
    s = Scheduler(a, mode)
    work = list(arrivals(cfg["count"], rate, burst, cfg["seed"]))
    start = time.perf_counter()
    pending = work.copy()
    rows = []
    while pending or s.queue:
        now = time.perf_counter()
        while pending and start + pending[0][0] <= now:
            at, r = pending.pop(0)
            r.arrival = start + at
            r.deadline = r.arrival + cfg["deadline"]
            s.add(r)
        batch = s.take()
        if batch:
            s.run(batch)
        elif pending:
            time.sleep(max(0, start + pending[0][0] - time.perf_counter()))
    duration = time.perf_counter() - start
    for at, r in work:
        rows.append(
            {
                "arrival": at,
                "priority": r.priority,
                "status": r.status,
                "reason": r.reason,
                "metrics": r.metrics,
                "correct": r.text.strip() == "7",
            }
        )
    return {
        "duration": duration,
        "mode": mode,
        "rate": rate,
        "bursty": burst,
        "rep": rep,
        "rows": rows,
    }


if __name__ == "__main__":
    cfg = yaml.safe_load(Path("configs/experiments/queue.yaml").read_text())
    root = Path(sys.argv[1])
    root.mkdir(parents=True)
    a = Adapter(cfg["model"])
    save(root / "warmup.json", trial(a, dict(cfg, count=2), "fixed", 10, True, 0))
    trials = [
        (mode, rate, rate == max(cfg["rates"]), rep)
        for mode in cfg["modes"]
        for rate in cfg["rates"]
        for rep in range(cfg["repeats"])
    ]
    random.Random(cfg["seed"]).shuffle(trials)
    for i, trial_args in enumerate(trials):
        save(root / f"trial-{i}.json", trial(a, cfg, *trial_args))
