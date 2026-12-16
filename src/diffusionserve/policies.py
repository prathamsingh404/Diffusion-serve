"""Confidence is a ranking signal. Every policy has an explicit transfer floor."""

import torch


def score(logits, policy):
    pred = logits.argmax(-1)
    if policy == "reference":
        conf = logits.softmax(-1).gather(-1, pred.unsqueeze(-1)).squeeze(-1)
        return pred, conf, conf
    z = logits.float()
    norm = z.logsumexp(-1)
    conf = (z.amax(-1) - norm).exp()
    if policy == "entropy":
        logp = z - norm.unsqueeze(-1)
        return pred, conf, (logp.exp() * logp).sum(-1)
    return pred, conf, conf


def select(o, rank, conf, eligible, streak, k):
    if o.policy == "fixed":
        return eligible.nonzero().flatten()[:k]
    base = rank.masked_fill(~eligible, -torch.inf).topk(k).indices
    if o.policy not in ("threshold", "stability", "adaptive"):
        return base
    passing = eligible & (conf >= o.threshold)
    if o.policy == "stability":
        passing &= streak >= o.window
    passing[base] = True
    return passing.nonzero().flatten()
