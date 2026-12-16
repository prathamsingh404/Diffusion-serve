"""Byte accounting for one resident model, one CUDA allocator and advisory software limits."""

import gc
import math
import threading
from contextlib import contextmanager
from time import perf_counter

import psutil
import torch

GiB = 2**30


def snapshot(cuda=True):
    data = {"rss": psutil.Process().memory_info().rss}
    if not cuda:
        return dict(data, allocated=0, reserved=0, free=2**60)
    free, total = torch.cuda.mem_get_info()
    data.update(
        free=free,
        device_used=total - free,
        allocated=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
    )
    try:
        import pynvml as nv

        nv.nvmlInit()
        try:
            h = nv.nvmlDeviceGetHandleByIndex(0)
            data.update(
                nvml_used=nv.nvmlDeviceGetMemoryInfo(h).used,
                temperature=nv.nvmlDeviceGetTemperature(h, 0),
                watts=nv.nvmlDeviceGetPowerUsage(h) / 1000,
            )
        finally:
            nv.nvmlShutdown()
    except (ImportError, RuntimeError, AttributeError):
        pass
    except nv.NVMLError as e:
        data["nvml_error"] = type(e).__name__
    return data


def estimate(
    batch, total, vocab=151936, bytes_per=2, active=None, chunk=None, cache=False
):
    rows = batch * (active or total)
    logits = rows * min(chunk or vocab, vocab) * bytes_per
    return {
        "logits": logits,
        "probability": rows * min(chunk or vocab, vocab) * 4,
        "activations": batch * total * (896 * 8 + 4864 * 3) * bytes_per,
        "attention": batch * total**2 * (4 + 14 * 4),
        "temporary": 64 * 2**20 + 2 * logits,
        "cache": batch * total * 24 * 2 * 128 * bytes_per * 3 if cache else 0,
    }


def predict(profiles, batch, total, analytic, mode):
    if mode == "analytic" or not profiles:
        return analytic
    nearest = min(
        profiles,
        key=lambda p: abs(p["batch"] - batch) * total + abs(p["total"] - total),
    )
    if mode == "nearest":
        return nearest["increment"]
    if mode != "conservative":
        raise ValueError("unknown estimator")
    # Bracket within batch. Never extrapolate a favorable correction.
    points = sorted(
        (p["total"], p["increment"]) for p in profiles if p["batch"] == batch
    )
    lower = [p for p in points if p[0] <= total]
    upper = [p for p in points if p[0] >= total]
    if not lower or not upper:
        return analytic
    x, y = lower[-1]
    z, w = upper[0]
    interpolated = y + (w - y) * (total - x) / max(1, z - x)
    return max(analytic, math.ceil(interpolated), y, w)


class Guard:
    def __init__(self, budget=7, margin=0.35, profiles=()):
        if not (0 < budget <= 8 and 0 <= margin < budget):
            raise ValueError("invalid GiB budget or margin")
        self.budget = int(budget * GiB)
        self.margin = int(margin * GiB)
        self.profiles = profiles
        self.pending = 0
        self.lock = threading.Lock()

    def decision(self, stats, amount):
        reusable = max(0, stats["reserved"] - stats["allocated"])
        available = (
            min(self.budget - stats["allocated"], stats["free"] + reusable)
            - self.margin
        )
        if amount > available:
            return "reject"
        return "admit" if amount + self.pending <= available else "queue"

    @contextmanager
    def reserve(self, stats, amount):
        with self.lock:
            action = self.decision(stats, amount)
            if action == "admit":
                self.pending += amount
        try:
            yield action
        finally:
            with self.lock:
                if action == "admit":
                    self.pending -= amount


def guarded(a, rs, execute, guard, retry=True):
    s = a.spec
    o = rs[0].options
    prefix = max(len(r.ids) for r in rs)
    if s.block:
        prefix = math.ceil(prefix / o.block) * o.block
    total = prefix + o.length + max(len(r.tail) for r in rs)
    stats = snapshot(s.device == "cuda")
    parts = estimate(
        len(rs),
        total,
        s.vocab,
        active=min(o.length, o.block)
        if o.projection in ("selective", "hybrid")
        else None,
        cache=o.cache not in ("none", "upstream")
        or (s.block and o.cache == "upstream"),
        chunk=o.chunk if o.projection in ("chunked", "hybrid") else None,
    )
    if (
        o.policy == "entropy"
        or o.projection in ("stable", "chunked", "hybrid")
        or o.policy != "reference"
    ):
        parts["temporary"] += parts["logits"] * 6
    profiles = [p for p in guard.profiles if p["revision"] == s.revision]
    amount = predict(profiles, len(rs), total, sum(parts.values()), "conservative")
    with guard.reserve(stats, amount) as action:
        for r in rs:
            r.metrics.update(
                before=stats,
                estimate=parts,
                predicted=amount,
                weights=a.weights,
                total=total,
                batch=len(rs),
                admission=action,
            )
        if action != "admit":
            for r in rs:
                r.reason = "budget" if action == "reject" else "busy"
                if action == "reject":
                    r.move("REJECTED")
            return
        try:
            execute(a, rs)
            return
        except torch.cuda.OutOfMemoryError as error:
            for r in rs:
                r.metrics.update(oom=str(error), failed_batch=[z.id for z in rs])
    start = perf_counter()
    gc.collect()
    if s.device == "cuda":
        torch.cuda.empty_cache()
    for r in rs:
        if r.status in ("COMPLETED", "CANCELLED"):
            continue
        r.metrics["recovery_ms"] = (perf_counter() - start) * 1000
        if retry and len(rs) > 1:
            # Fresh attempt with unchanged request semantics.
            from dataclasses import replace

            single = replace(
                r, status="QUEUED", trace=[], step=0, metrics=r.metrics.copy()
            )
            guarded(a, [single], execute, guard, False)
            r.__dict__.update(single.__dict__)
        else:
            r.error = "CUDA allocation failure"
            r.reason = "oom"
            r.move("FAILED")
