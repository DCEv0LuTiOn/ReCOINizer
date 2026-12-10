import torch

from train import bestimme_geraet


def test_bestimme_geraet_bevorzugt_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)

    assert bestimme_geraet() == "0"


def test_bestimme_geraet_nutzt_intel_xpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)

    assert bestimme_geraet() == "xpu:0"


def test_bestimme_geraet_faellt_auf_cpu_zurueck(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)

    assert bestimme_geraet() == "cpu"
