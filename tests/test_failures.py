import pytest
import torch

from diffusionserve.engine import generate
from diffusionserve.memory import Guard
from diffusionserve.models import Spec, Synthetic
from diffusionserve.quality import validate
from diffusionserve.state import Options, Request


def test_invalid_logits():
    a = Synthetic()
    a.project = lambda h: h * float("nan")
    r = Request("hello")
    with pytest.raises(FloatingPointError):
        generate(a, [r])
    assert r.status == "FAILED"


def test_incomplete():
    a = Synthetic()
    a.project = lambda h: torch.zeros_like(h)
    r = Request("hello", Options(4, 4))
    generate(a, [r])
    assert r.status == "INCOMPLETE"


def test_budget():
    r = Request("hello")
    generate(Synthetic(), [r], Guard(0.01, 0))
    assert r.status == "REJECTED"


def test_mixed_eos():
    class Block(Synthetic):
        spec = Spec("bd3lm", "test", 0, 1, 2, 128, 32, "cpu", "float32")

        def project(self, h):
            z = torch.zeros_like(h)
            z[0, :, 1] = 10
            z[1, :, 7] = 10
            return z

    rs = [Request(x, Options(64, 4, cache="none")) for x in ("a", "b")]
    generate(Block(), rs)
    assert [r.status for r in rs] == ["COMPLETED"] * 2
    assert [r.metrics["actual"] for r in rs] == [0, 64]
    assert len(rs[0].output) == 32


def test_malformed():
    assert not validate("json", "NaN", {})["correct"]
