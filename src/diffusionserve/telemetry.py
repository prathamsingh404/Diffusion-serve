import json
from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    return perf_counter()


class Timer:
    def __init__(self, device, enabled=True):
        self.gpu = device == "cuda"
        self.enabled = enabled
        self.spans = []

    def mark(self):
        if not self.enabled:
            return None
        if self.gpu:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return perf_counter()

    def add(self, name, start):
        stop = self.mark()
        if self.enabled:
            self.spans.append((name, start, stop))
        return stop

    def totals(self):
        result = {}
        for name, start, end in self.spans:
            ms = start.elapsed_time(end) if self.gpu else (end - start) * 1000
            result[name] = result.get(name, 0) + ms
        return result


def record(r, timer, x, pred, conf, eligible, idx, limit, previous, mask_id):
    if r.options.trace not in ("step", "detailed"):
        return
    if x.is_cuda:
        torch.cuda.synchronize()
    positions = eligible.nonzero().flatten()
    probs = conf[positions].float().tolist()
    ids = pred[positions].tolist()
    keys = positions.tolist()
    changes = sum(previous.get(k, val) != val for k, val in zip(keys, ids))
    before = len(keys)
    after = int(x[positions].eq(mask_id).sum())
    row = dict(
        step=r.step,
        block=r.block,
        active=before,
        before=before,
        after=after,
        committed=before - after,
        remasked=0,
        changes=changes,
        mean=float(np.mean(probs)),
        p10=float(np.percentile(probs, 10)),
        median=float(np.median(probs)),
        p90=float(np.percentile(probs, 90)),
        allocated=torch.cuda.memory_allocated() if x.is_cuda else 0,
        cache_refresh=False,
        **timer.totals(),
    )
    if r.options.trace == "detailed":
        row.update(
            canvas=x[:limit].tolist(),
            positions=keys,
            predictions=ids,
            confidence=probs,
            stable=[previous.get(k) == v for k, v in zip(keys, ids)],
            selected=idx.tolist(),
        )
    previous.update(zip(keys, ids))
    r.trace.append(row)


def summary(r):
    return {
        "id": r.id,
        "status": r.status,
        "reason": r.reason,
        "metrics": r.metrics,
        "options": asdict(r.options),
        "error": r.error,
    }


def export(r, path):
    if r.options.trace == "off":
        return
    with open(path, "w", encoding="utf8") as f:
        for row in [summary(r), *r.trace]:
            print(json.dumps(row, allow_nan=False), file=f)


def replay(path):
    with open(path, encoding="utf8") as f:
        header = json.loads(next(f))
        for line in f:
            row = json.loads(line)
            if "canvas" in row:
                visible = [
                    "[MASK]" if j == header["metrics"]["mask"] else str(j)
                    for j in row["canvas"]
                ]
                yield f"{row['step']:03} committed IDs " + " ".join(visible)
            else:
                yield f"{row['step']:03} block {row['block']} unresolved {row['before']} -> {row['after']}"
