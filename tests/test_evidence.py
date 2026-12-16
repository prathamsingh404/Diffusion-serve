"""Audit the shipped observations without a CUDA device."""

import json
from pathlib import Path

import pytest
import yaml

from diffusionserve.report import queues, rows, summarize

ROOT = Path("results")


def test_registry():
    records = sorted(Path("configs/registry").glob("*.yaml"))
    assert len(records) == 13
    for i, path in enumerate(records):
        record = yaml.safe_load(path.read_text())
        assert record["id"].startswith(f"E{i:02}_")
        for field in ("config", "raw", "processed", "environment", "errors"):
            if record[field]:
                assert Path(record[field]).exists()


def test_summary():
    pilot = summarize(ROOT / "raw/pilot")
    assert len(pilot) == 14 and not any(r["success"] for r in pilot)
    assert len(rows(ROOT / "raw/pilot/calibration.jsonl")) == 84
    assert {r["case"] for r in rows(ROOT / "raw/pilot/calibration.jsonl")}.isdisjoint(
        {r["case"] for r in rows(ROOT / "raw/pilot/test.jsonl")}
    )
    assert (
        sum(
            r["outcome"] == "passed"
            for r in [
                json.loads(f.read_text())
                for f in (ROOT / "raw/code-final").glob("*.json")
            ]
        )
        == 2
    )
    assert json.loads((ROOT / "multiblock.json").read_text())["match"]
    assert queues(ROOT / "raw/queue").attempts.sum() == 240


def test_headline():
    import statistics

    data = rows(ROOT / "raw/ablation/test.jsonl")

    def cell(mode):
        return [r for r in data if r["name"] == mode and r["case"] == 2]

    base = cell("reference")
    selected = cell("selective")
    assert len(base) == len(selected) == 3
    assert all(r["output"] == base[0]["output"] for r in selected + base)
    assert statistics.mean(r["peak"] / 2**20 for r in base) == pytest.approx(
        1247.2, abs=0.1
    )
    assert statistics.mean(r["peak"] / 2**20 for r in selected) == pytest.approx(
        998.5, abs=0.1
    )
    memory = json.loads((ROOT / "raw/memory/analysis.json").read_text())
    assert (memory["attempts"], memory["completed"], memory["rejected"]) == (
        117,
        105,
        12,
    )


def test_summary_artifacts(tmp_path):
    from diffusionserve.profile import save

    p = tmp_path / "stats.json"
    save(p, summarize(ROOT / "raw/transfer"))
    assert len(json.loads(p.read_text())) == 4
    assert not p.with_suffix(".tmp").exists()
