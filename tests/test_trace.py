from diffusionserve.engine import generate
from diffusionserve.models import Synthetic
from diffusionserve.state import Options, Request
from diffusionserve.telemetry import export, replay


def test_replay(tmp_path):
    r = Request("Hello", Options(4, 4, trace="detailed"))
    generate(Synthetic(), [r])
    path = tmp_path / "out"
    export(r, path)
    lines = list(replay(path))
    assert (
        len(lines) == 4 and lines[0].count("[MASK]") == 3 and "[MASK]" not in lines[-1]
    )
    assert sum(t["committed"] for t in r.trace) == 4
