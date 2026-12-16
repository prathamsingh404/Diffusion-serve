"""Greedy absorbing-mask sampler. Request-owned tensors live only for a batch."""

import math
from time import perf_counter

import torch

from .cache import Prefix, restore
from .memory import Guard, guarded
from .models import attention
from .policies import select
from .projection import reduce_head
from .state import EDGES, transfers
from .telemetry import Timer, record, sync


def generate(adapter, requests, guard=None):
    if not requests or len({r.options for r in requests}) != 1:
        raise ValueError("incompatible batch")
    try:
        for r in requests:
            if r.status != "QUEUED":
                raise ValueError("request already consumed")
            if r.check() and not r.metrics.pop("prepared", False):
                r.prepare(adapter)
        live = [r for r in requests if r.status == "QUEUED"]
        if live:
            guarded(adapter, live, execute, guard or Guard())
    except Exception as e:
        for r in requests:
            if r.status in EDGES:
                r.error = str(e)
                r.move("FAILED")
        raise
    return requests


@torch.inference_mode()
def execute(a, rs):
    s = a.spec
    o = rs[0].options
    b = len(rs)
    n = o.length
    prefix = max(len(r.ids) for r in rs)
    if s.block:
        prefix = math.ceil(prefix / o.block) * o.block
    total = prefix + n + max(len(r.tail) for r in rs)
    if total > s.context:
        raise ValueError("padded context overflow")
    started = sync(s.device)
    if s.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    previous = [{} for r in rs]
    timers = []
    x = torch.full(
        (b, total), s.pad if s.block else s.eos, device=s.device, dtype=torch.long
    )
    valid = torch.zeros_like(x, dtype=torch.bool)
    starts = []
    for i, r in enumerate(rs):
        r.metrics.update(
            mask=s.mask,
            queue_ms=max(
                0, (started - r.arrival) * 1000 - r.metrics["tokenization_ms"]
            ),
        )
        r.move("ADMITTED")
        start = prefix if s.block else len(r.ids)
        starts.append(start)
        left = start - len(r.ids)
        end = start + n + len(r.tail)
        x[i, left:end] = torch.tensor(r.ids + [s.mask] * n + r.tail, device=x.device)
        valid[i, left:end] = True
        r.move("INITIALIZED")
        r.move("DENOISING")
    initial = x.clone()
    frozen = initial != s.mask
    mask, pos = attention(valid, o.block if s.block else 0, a.dtype)
    blocks = math.ceil(n / o.block)
    per = math.ceil(o.steps / blocks)
    done = [False] * b
    ends = [n] * b
    refreshes = hits = cache_bytes = 0
    for block in range(blocks):
        offset = block * o.block
        width = min(o.block, n - offset)
        limit = prefix + offset + width if s.block else total
        active = torch.zeros_like(valid)
        for i, start in enumerate(starts):
            active[i, start + offset : start + offset + width] = True
        last = streak_prev = None
        resolved = set()
        cache = Prefix(o, min(starts) + offset)
        for k in transfers(width, per):
            rows = [
                i
                for i, r in enumerate(rs)
                if i not in resolved
                and not done[i]
                and r.status == "DENOISING"
                and r.check()
            ]
            if not rows:
                break
            timer = Timer(s.device, o.trace != "off")
            timers.append(timer)
            t = timer.mark()
            hidden, cut, refreshed = cache.forward(
                a, x[:, :limit], mask[:, :, :limit, :limit], pos[:, :limit]
            )
            t = timer.add("backbone_ms", t)
            eligible = active[:, :limit] & x[:, :limit].eq(s.mask)
            pred, conf, rank = restore(
                reduce_head(a, hidden, eligible[:, cut:], o), cut
            )
            streak = None
            if o.policy == "stability":
                streak = (
                    torch.ones_like(pred)
                    if last is None
                    else torch.where(pred == last, streak_prev + 1, 1)
                )
                last, streak_prev = pred, streak
            if not torch.isfinite(conf).all():
                raise FloatingPointError("nonfinite output")
            del hidden

            t = timer.add("projection_confidence_ms", t)
            for i in rows:
                r = rs[i]
                r.step += 1
                r.block = block
                begin = prefix + offset if s.block else 0
                allowed = eligible[i, begin:]
                amount = k
                if o.policy in ("threshold", "adaptive", "stability"):
                    count = int(allowed.sum())
                    amount = min(k, count)
                idx = (
                    select(
                        o,
                        rank[i, begin:],
                        conf[i, begin:],
                        allowed,
                        None if streak is None else streak[i, begin:],
                        amount,
                    )
                    + begin
                )
                if (
                    o.policy in ("threshold", "adaptive", "stability")
                    and len(idx) == count
                ):
                    resolved.add(i)
                x[i, idx] = pred[i, idx]
                t = timer.add("sampling_ms", t)
                record(
                    r,
                    timer,
                    x[i],
                    pred[i],
                    conf[i],
                    eligible[i],
                    idx,
                    limit,
                    previous[i],
                    s.mask,
                )
                if r.trace:
                    r.trace[-1].update(cache_refresh=refreshed, cache_bytes=cache.bytes)
                t = timer.mark()
        refreshes += cache.refreshes
        hits += cache.hits
        cache_bytes = max(cache.bytes, cache_bytes)
        for i, r in enumerate(rs):
            if (s.block or o.policy == "adaptive") and s.eos in x[i, prefix:limit]:
                if not done[i]:
                    ends[i] = offset + width
                done[i] = True
        for r in rs:
            if "first_block_ms" not in r.metrics:
                r.metrics["first_block_ms"] = (sync(s.device) - started) * 1000
        if all(done):
            break
    for i, r in enumerate(rs):
        if r.status != "DENOISING" or not r.check():
            continue
        start = starts[i]
        ids = x[i, start : min(limit, start + ends[i])].tolist()
        if s.mask in ids:
            r.reason = "unresolved masks"
            r.move("INCOMPLETE")
            continue
        validation = perf_counter()
        r.move("VALIDATING")
        if not torch.equal(x[i, frozen[i]], initial[i, frozen[i]]):
            raise RuntimeError("immutable position changed")
        r.output = ids
        r.reason = "eos" if s.eos in ids else "length"
        visible = ids[: ids.index(s.eos)] if s.eos in ids else ids
        r.text = a.decode(visible)
        r.metrics.update(
            committed=len(ids),
            first_stable_ms=(perf_counter() - started) * 1000,
            validation_ms=(perf_counter() - validation) * 1000,
            peak=torch.cuda.max_memory_allocated() if x.is_cuda else 0,
            reserved_peak=torch.cuda.max_memory_reserved() if x.is_cuda else 0,
            calls=len(timers) + (refreshes if s.block and o.cache != "none" else 0),
            cache_hits=hits,
            cache_refreshes=refreshes,
            cache_bytes=cache_bytes,
            actual=len(visible),
            steps=r.step,
            total_ms=(perf_counter() - r.arrival) * 1000,
        )
        sync(s.device)
        for timer in timers:
            for key, value in timer.totals().items():
                r.metrics[key] = r.metrics.get(key, 0) + value
        r.metrics["forward_ms"] = r.metrics.get("backbone_ms", 0) + r.metrics.get(
            "projection_confidence_ms", 0
        )
        r.move("COMPLETED")
