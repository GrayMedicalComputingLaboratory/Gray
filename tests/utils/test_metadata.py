import json
from datetime import datetime
from types import SimpleNamespace

import torch

from grayai.utils import get_environment_info, save_metadata


def test_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "not-for-export")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    path = save_metadata(tmp_path / "run")
    assert path.name == "metadata.json"
    text = path.read_text(encoding="utf-8")
    assert "not-for-export" not in text
    data = json.loads(text)
    assert datetime.fromisoformat(data["created_at"]).tzinfo
    assert data["environment"] == get_environment_info()
    assert data["environment"]["gpus"] == []


def test_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda i: SimpleNamespace(name=f"gpu{i}", total_memory=100),
    )
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 9000)
    assert get_environment_info()["gpus"][1] == {"name": "gpu1", "memory_bytes": 100}
