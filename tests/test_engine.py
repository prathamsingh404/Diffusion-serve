import json
import os
from pathlib import Path

import pytest

from diffusionserve.engine import generate
from diffusionserve.models import Adapter, Synthetic
from diffusionserve.state import Options, Request


def test_masks():
    rs = [
        Request(x, Options(7, 4, 4, trace="detailed"), suffix="end")
        for x in ("ab", "abcde")
    ]
    generate(Synthetic(), rs)
    for r in rs:
        assert r.status == "COMPLETED" and 0 not in r.output
        for t in r.trace:
            assert t["canvas"][: len(r.ids)] == r.ids
            assert t["canvas"][len(r.ids) + 7 : len(r.ids) + 10] == r.tail


def test_cancel():
    r = Request("cancel", deadline=0)
    generate(Synthetic(), [r])
    assert r.status == "CANCELLED"


@pytest.mark.gpu
@pytest.mark.parametrize("arch", ["mdlm", "bd3lm"])
def test_reference(arch):
    if os.getenv("RUN_GPU") != "1":
        pytest.skip("set RUN_GPU=1 after fetch")
    a = Adapter("tiny-a2d-" + arch)
    ref = json.loads(Path(f"results/reference-{arch}.json").read_text())
    assert a.weights == 2 * ref["parameters"]
    for row in ref["rows"]:
        r = Request(row["prompt"], Options(32, 16, 32, trace="detailed"))
        generate(a, [r])
        assert r.ids == row["input"]
        assert [t["canvas"] for t in r.trace] == row["history"][1:]
        assert r.output == row["output"]
