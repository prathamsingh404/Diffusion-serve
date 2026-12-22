import pytest
import torch

from diffusionserve.models import Synthetic
from diffusionserve.projection import chunked, reduce_head
from diffusionserve.state import Options


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_chunk(dtype):
    torch.manual_seed(1)
    head = torch.nn.Linear(12, 67, dtype=dtype)
    h = torch.randn(9, 12, dtype=dtype)
    z = head(h).float()
    indices, p, _ = chunked(head, h, 13)
    expected, ids = z.softmax(-1).max(-1)
    assert torch.equal(ids, indices)
    torch.testing.assert_close(p, expected, atol=1e-3, rtol=0.01)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    assert not chunked(head, h, 3)[0].any()


def test_select():
    h = torch.randn(2, 6, 45)
    e = torch.rand(2, 6) > 0.3
    ids, p, _ = reduce_head(Synthetic(), h, e, Options(projection="selective"))
    assert torch.equal(ids[e], h[e].argmax(-1)) and not p[~e].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_projection_partial_last_chunk(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unsupported")
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(17)
        head = torch.nn.Linear(128, 4099, device="cuda", dtype=dtype)
        hidden = torch.randn(97, 128, device="cuda", dtype=dtype)
        expected, ids = head(hidden).float().softmax(-1).max(-1)
        actual_ids, probabilities, _ = chunked(head, hidden, 257)
        assert torch.equal(actual_ids, ids)
        torch.testing.assert_close(probabilities, expected, atol=1e-3, rtol=0.01)
