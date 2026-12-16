import pytest
import torch

from diffusionserve.models import REGISTRY, attention, resolve, validate


def test_mask():
    valid = torch.tensor([[False, True, True, True]])
    mask, p = attention(valid, 2, torch.float32)
    assert not mask[0, 0, 1, 2] and mask[0, 0, 2, 3] and not mask[0, 0, :, 0].any()
    assert p.tolist() == [[0, 0, 1, 2]]
    full, _ = attention(valid, 0, torch.float32)
    assert full[0, 0, 1, 3] == 0 and full[0, 0, 1, 0] < -1e5


def test_registry():
    for key, s in REGISTRY.items():
        assert resolve(key) == s
        with pytest.raises(ValueError):
            validate(object(), s)
    with pytest.raises(ValueError):
        resolve("unknown")
