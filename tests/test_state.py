import pytest
from hypothesis import given
from hypothesis import strategies as st

from diffusionserve.models import Synthetic
from diffusionserve.state import Options, Request, transfers


@given(st.integers(1, 128), st.integers(1, 256))
def test_counts(n, s):
    values = list(transfers(n, s))
    assert sum(values) == n and min(values) > 0 and len(values) <= s


def test_state():
    r = Request("x")
    with pytest.raises(ValueError):
        r.move("COMPLETED")
    r.cancel.set()
    assert not r.check()
    with pytest.raises(ValueError):
        r.move("FAILED")


@pytest.mark.parametrize(
    "p,o",
    [
        ("", Options()),
        ("x", Options(0)),
        ("x", Options(steps=0)),
        ("x" * 120, Options()),
    ],
)
def test_bad(p, o):
    with pytest.raises(ValueError):
        Request(p, o).prepare(Synthetic())
