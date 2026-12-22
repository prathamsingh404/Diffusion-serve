"""KV state is private to a single block of one batch."""

from copy import deepcopy

import torch


class Prefix:
    def __init__(self, options, start):
        self.o = options
        self.start = start
        self.kv = None
        self.age = 0
        self.bytes = 0
        self.refreshes = self.hits = 0

    def forward(self, a, x, mask, pos):
        mode = self.o.cache
        if mode == "upstream":
            mode = "exact" if a.spec.block else "none"
        if mode == "none":
            return a.forward(x, mask, pos).last_hidden_state, 0, False
        cut = self.start
        refresh = self.kv is None or (
            mode == "approximate" and self.age >= self.o.refresh
        )
        if refresh:
            self.refreshes += 1
            self.age = 0
            width = cut if mode == "exact" else x.shape[1]
            out = a.forward(
                x[:, :width],
                mask[:, :, :width, :width].contiguous(),
                pos[:, :width],
                cache=True,
            )
            self.kv = out.past_key_values
            # DynamicCache accepts a negative removal count across both APIs.
            # Exact prefill already ends at the boundary and needs no crop.
            if width > cut:
                self.kv.crop(cut - width)
            self.bytes = sum(
                t.untyped_storage().nbytes()
                for layer in self.kv.layers
                for t in (layer.keys, layer.values)
            )
            if mode == "approximate":
                self.age = 1
                return out.last_hidden_state, 0, True
        self.hits += 1
        self.age += 1
        hidden = a.forward(
            x[:, cut:], mask[:, :, cut:, :], pos[:, cut:], past=deepcopy(self.kv)
        ).last_hidden_state
        return hidden, cut, refresh


def restore(values, cut):
    if not cut:
        return values
    return tuple(torch.nn.functional.pad(v, (cut, 0)) for v in values)
