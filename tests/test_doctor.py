from diffusionserve.doctor import doctor


def test_cpu(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    report = doctor()
    assert not report["cuda"] and report["ram"] > 0 and "device" not in report
