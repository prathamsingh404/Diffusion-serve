"""Greedy absorbing-mask sampler. Request-owned tensors live only for a batch."""

import math
from time import perf_counter

import torch

from .models import attention
from .state import EDGES, transfers


def generate(adapter, requests):
    if not requests or len({r.options for r in requests}) != 1:
        raise ValueError("incompatible batch")
    try:
        for r in requests:
            if r.status != "QUEUED":
                raise ValueError("request already consumed")
            if r.check():
                r.prepare(adapter)
        live = [r for r in requests if r.status == "QUEUED"]
        if live:
            execute(adapter, live)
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
    x = torch.full(
        (b, total), s.pad if s.block else s.eos, device=s.device, dtype=torch.long
    )
    valid = torch.zeros_like(x, dtype=torch.bool)
    starts = []
    for i, r in enumerate(rs):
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
    for block in range(blocks):
        offset = block * o.block
        width = min(o.block, n - offset)
        limit = prefix + offset + width if s.block else total
        active = torch.zeros_like(valid)
        for i, start in enumerate(starts):
            active[i, start + offset : start + offset + width] = True
        for k in transfers(width, per):
            rows = [
                i
                for i, r in enumerate(rs)
                if not done[i] and r.status == "DENOISING" and r.check()
            ]
            if not rows:
                return
            out = a.forward(x[:, :limit], mask[:, :, :limit, :limit], pos[:, :limit])
            logits = a.project(out.last_hidden_state)
            pred = logits.argmax(-1)
            conf = logits.softmax(-1).gather(-1, pred.unsqueeze(-1)).squeeze(-1)
            if not torch.isfinite(conf).all():
                raise FloatingPointError("nonfinite output")
            del logits, out
            eligible = active[:, :limit] & x[:, :limit].eq(s.mask)
            scores = conf.masked_fill(~eligible, -torch.inf)
            for i in rows:
                r = rs[i]
                r.step += 1
                r.block = block
                begin = prefix + offset if s.block else 0
                idx = scores[i, begin:].topk(k).indices + begin
                x[i, idx] = pred[i, idx]
                if o.trace == "detailed":
                    r.trace.append({"canvas": x[i, :limit].tolist()})
        for i, r in enumerate(rs):
            if s.block and s.eos in x[i, prefix:limit]:
                done[i] = True
        if all(done):
            break
    for i, r in enumerate(rs):
        if r.status != "DENOISING" or not r.check():
            continue
        start = starts[i]
        ids = x[i, start : min(limit, start + n)].tolist()
        if s.mask in ids:
            r.reason = "unresolved masks"
            r.move("INCOMPLETE")
            continue
        r.move("VALIDATING")
        if not torch.equal(x[i, frozen[i]], initial[i, frozen[i]]):
            raise RuntimeError("immutable position changed")
        r.output = ids
        r.reason = "eos" if s.eos in ids else "length"
        visible = ids[: ids.index(s.eos)] if s.eos in ids else ids
        r.text = a.decode(visible)
        r.metrics.update(
            actual=len(visible),
            steps=r.step,
            total_ms=(perf_counter() - r.arrival) * 1000,
        )
        r.move("COMPLETED")
