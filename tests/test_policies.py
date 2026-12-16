import pytest
import torch

from diffusionserve.engine import generate
from diffusionserve.models import Synthetic
from diffusionserve.policies import score, select
from diffusionserve.state import Options, Request


@pytest.mark.parametrize(
    "policy", ["fixed", "rank", "threshold", "stability", "entropy"]
)
def test_progress(policy):
    r = Request("test", Options(8, 4, policy=policy, threshold=0.1))
    generate(Synthetic(), [r])
    assert len(r.output) == 8 and r.step <= 4 and r.status == "COMPLETED"
    if policy == "threshold":
        assert r.step == 1


def test_stability():
    x = torch.tensor([0.8, 0.9, 0.9])
    assert len(
        select(
            Options(policy="stability", threshold=0.7),
            x,
            x,
            x > 0,
            torch.tensor([1, 1, 2]),
            1,
        )
    ) in [1, 2]


def test_conf():
    x = torch.tensor([[9000.0, 9000.0, -9000.0]])
    ids, p, _ = score(x, "rank")
    assert ids.item() == 0 and abs(p.item() - 0.5) < 0.001
