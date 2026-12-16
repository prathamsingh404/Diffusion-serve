import pytest

from diffusionserve.quality import check_split, choose, fit, frontier, validate


def test_split():
    with pytest.raises(ValueError):
        fit([{"split": "test"}])
    with pytest.raises(ValueError):
        check_split([{"split": s, "prompt": "a"} for s in ("test", "calibration")])


def test_select():
    a = {
        "name": "reference",
        "revision": "a",
        "task": "json",
        "length": 8,
        "low": 1,
        "high": 9,
        "peak": 10,
        "ms": 10,
        "completion": 1,
        "quality": 0.7,
    }
    b = dict(a, name="rank", ms=5)
    assert frontier([a, b]) == [b]
    assert choose([a, b], "a", "json", 4, 8, 11, 0.7)[0] == b
    assert choose([a], "a", "json", 4, 8, 11, 0.8)[1] == "infeasible"
    assert choose([a], "a", "json", 44, 8, 11, 0.5)[1] == "out of distribution"


def test_score():
    assert not validate("json", '{"x":true}', {"x": 1})["correct"]
    assert not validate("json", "{}", {"x": 1})["fields"]
    assert validate("qa", "ac AC", "ac")["f1"] == pytest.approx(2 / 3)
