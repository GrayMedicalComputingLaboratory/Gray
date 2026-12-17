import argparse
import logging
import re
from unittest.mock import patch

import pytest
import yaml

from grayai.utils import log_config, snapshot


def test_snapshot_layout_and_repeat(tmp_path, caplog):
    files = ["src/train.py", "config/dataset/x.yml", "config/model.json", "run.sh", "demo.ipynb"]
    ignored = [
        ".env",
        ".env.json",
        "venv/train.py",
        ".git/config.json",
        "__pycache__/x.py",
        "model.pt",
        "config/secrets.yaml",
        "outputs/previous.json",
    ]
    for name in files + ignored:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original")
    with caplog.at_level(logging.INFO, logger="grayai.snapshot"):
        saved = snapshot(tmp_path, tmp_path / "outputs")
    assert "📷" in caplog.text and "5 files" in caplog.text and "\x1b" not in caplog.text
    assert saved == tmp_path / "outputs/snapshot"
    assert {p.relative_to(saved).as_posix() for p in saved.rglob("*") if p.is_file()} == set(files)
    (tmp_path / "src/train.py").write_text("new")
    second = snapshot(tmp_path, tmp_path / "outputs")
    assert second.name == "snapshot-2"
    assert (saved / "src/train.py").read_text() == "original"
    assert (second / "src/train.py").read_text() == "new"


def test_empty_and_failed_capture(tmp_path):
    with pytest.raises(ValueError):
        snapshot(tmp_path, tmp_path)
    path = tmp_path / "test.py"
    path.touch()
    with pytest.raises(NotADirectoryError):
        snapshot(path, tmp_path)
    with patch("grayai.utils.snapshot.copy2", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            snapshot(tmp_path, tmp_path)
    assert list(tmp_path.iterdir()) == [path]
    snapshot(tmp_path, tmp_path)
    second = snapshot(tmp_path, tmp_path)
    assert list(second.iterdir()) == [second / "test.py"]


def test_config_folder_and_redaction(tmp_path, caplog):
    (tmp_path / "model").mkdir()
    (tmp_path / "model/resnet.yaml").write_text("depth: 50\nblocks: [2, 3]\n")
    (tmp_path / "train.json").write_text('{"lr": 0.01, "auth": [{"api_key":"hidden"}]}')
    (tmp_path / "skip.py").write_text("raise AssertionError")
    with caplog.at_level(logging.INFO, logger="grayai.snapshot"):
        log_config(tmp_path)
    for expected in ["model/resnet.yaml", "train.json", "lr: 0.01", "depth: 50", "blocks", "***"]:
        assert expected in caplog.text
    assert "hidden" not in caplog.text and "skip.py" not in caplog.text
    assert "\x1b" not in caplog.text


def test_color_and_types(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    path = tmp_path / "train.yml"
    path.write_text("epochs: 3")
    config = {"token": "hidden", "max_tokens": 8, "options": {}}
    with patch.object(logging.getLogger("grayai.snapshot"), "hasHandlers", return_value=False):
        log_config(path)
        log_config(config)
        log_config(argparse.Namespace(amp=True))
    raw = capsys.readouterr().out
    assert "\x1b[" in raw
    text = re.sub(r"\x1b\[[\d;]*m", "", raw)
    assert "CONFIG\n└── epochs\n    └── 3" in text
    assert "CONFIG\n└── amp\n    └── True" in text
    assert "├── max_tokens\n│   └── 8" in text
    assert "hidden" not in text and config["token"] == "hidden"


def test_config_yaml_layout(tmp_path, caplog):
    config = {
        "data": {"batch_size": 128, "columns": {"fold": None}, "transforms": [{"p": 0.5}]},
        "model": {"_target_": "timm.create_model", "pretrained": False},
        "ckpt_path": None,
        "tags": [],
    }
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with caplog.at_level(logging.INFO, logger="grayai.snapshot"):
        log_config(config)
        log_config(path)
    expected = """CONFIG
├── data
│   └── batch_size: 128
│       columns:
│         fold: null
│       transforms:
│       - p: 0.5
│
├── model
│   └── _target_: timm.create_model
│       pretrained: false
│
├── ckpt_path
│   └── None
└── tags
    └── []"""
    assert ["\n".join(line.rstrip() for line in msg.splitlines()) for msg in caplog.messages] == [
        expected,
        expected,
    ]


def test_config_rejects_bad_inputs(tmp_path):
    with pytest.raises(ValueError):
        log_config(tmp_path)
    bad = tmp_path / "weights.pt"
    bad.touch()
    with pytest.raises(ValueError):
        log_config(bad)
    path = tmp_path / "cfg.yaml"
    path.write_text("!!python/object:dummy {}")
    with pytest.raises(yaml.YAMLError):
        log_config(path)
    path.write_text("&a [*a]")
    with pytest.raises(ValueError, match="Circular"):
        log_config(path)
