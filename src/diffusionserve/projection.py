"""Greedy vocabulary projection on final normalized hidden states."""

import torch
from torch.nn.functional import linear

from .policies import score


def chunked(head, h, size):
    if size < 1:
        raise ValueError("invalid chunk")
    best = norm = index = None
    for start in range(0, head.out_features, size):
        end = start + size
        logits = linear(
            h,
            head.weight[start:end],
            None if head.bias is None else head.bias[start:end],
        ).float()
        local, ids = logits.max(-1)
        logz = logits.logsumexp(-1)
        if best is None:
            best, index, norm = local, ids, logz
        else:
            index = torch.where(local > best, ids + start, index)
            best = torch.maximum(best, local)
            norm = torch.logaddexp(norm, logz)
        del logits
    conf = (best - norm).exp()
    return index, conf, conf


def reduce_head(adapter, h, eligible, options):
    method = options.projection
    selected = method in ("selective", "hybrid")
    if selected:
        h = h[eligible]
    if method in ("chunked", "hybrid"):
        values = chunked(adapter.model.lm_head, h, options.chunk)
    else:
        values = score(
            adapter.project(h), "rank" if method == "stable" else options.policy
        )
    if not selected:
        return values

    def scatter(t):
        result = t.new_zeros(eligible.shape)
        result[eligible] = t
        return result

    return tuple(scatter(v) for v in values)
