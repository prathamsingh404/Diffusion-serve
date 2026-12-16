import pytest
import torch

from diffusionserve.memory import GiB, Guard, estimate, guarded, predict
from diffusionserve.models import Synthetic
from diffusionserve.state import Request


def test_guard():
    s = {"allocated": GiB, "reserved": 2 * GiB, "free": GiB}
    g = Guard(4, 0.5)
    with g.reserve(s, GiB) as v:
        assert v == "admit" and g.decision(s, GiB) == "queue"
    assert g.pending == 0 and g.decision(s, 2 * GiB) == "reject"
    with pytest.raises(ValueError):
        Guard(-1)


def test_estimate():
    assert estimate(2, 10, 100)["logits"] == 4000
    assert sum(estimate(2, 100).values()) > sum(estimate(1, 100).values())
    assert (
        predict(
            [{"batch": 1, "total": 50, "increment": 100}], 1, 500, 30, "conservative"
        )
        == 30
    )


def test_oom():
    calls = []

    def fail(a, rs):
        calls.append(len(rs))
        raise torch.cuda.OutOfMemoryError("test")

    a = Synthetic()
    rs = [Request("hello"), Request("hi")]
    for r in rs:
        r.prepare(a)
    guarded(a, rs, fail, Guard())
    assert calls == [2, 1, 1] and all(r.status == "FAILED" for r in rs)
