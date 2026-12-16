"""Additional CPU regression test for the dLLM samplers."""

import torch
from dllm.core.samplers.utils import get_num_transfer_tokens
from dllm.core.schedulers import LinearAlphaScheduler


def test_compacted_schedule_preserves_ragged_rows():
    counts = torch.tensor([0, 1, 3, 8, 13])
    masks = torch.arange(13)[None, :] < counts[:, None]
    for steps in (1, 3, 9, 32):
        out = get_num_transfer_tokens(masks, steps, LinearAlphaScheduler())
        assert torch.equal(out.sum(1), counts)
        assert (out >= 0).all()
        # Compaction must never schedule a transfer after the first pad.
        assert not ((out[:, :-1] == 0) & (out[:, 1:] > 0)).any()
