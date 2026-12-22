from diffusionserve.doctor import doctor


def test_cpu(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    report = doctor()
    assert not report["cuda"] and report["ram"] > 0 and "device" not in report


def test_doctor_matches_runtime_pin(monkeypatch):
    import tomllib
    from pathlib import Path

    manifest = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    pin = next(
        dep.split("==")[1]
        for dep in manifest["project"]["dependencies"]
        if dep.startswith("transformers==")
    )
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("diffusionserve.doctor.command", lambda *args: None)
    monkeypatch.setattr("diffusionserve.doctor.version", lambda name: pin)
    assert doctor()["model_api_match"]
    monkeypatch.setattr("diffusionserve.doctor.version", lambda name: "0.0.0")
    assert not doctor()["model_api_match"]
