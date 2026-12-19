import argparse
import logging
import re

import pytest
import yaml

from grayai.callback import load_config
from grayai.callbacks import logging as callback_logging


def test_config_export():
    assert load_config is callback_logging.load_config


def test_config_folder_and_redaction(tmp_path, capsys):
    (tmp_path / "model").mkdir()
    (tmp_path / "model/resnet.yaml").write_text("depth: 50\nblocks: [2, 3]\n")
    (tmp_path / "train.json").write_text('{"lr": 0.01, "auth": [{"api_key":"hidden"}]}')
    (tmp_path / "skip.py").write_text("raise AssertionError")
    (tmp_path / "secrets.yaml").write_text("password: hidden")
    (tmp_path / ".private.yml").write_text("name: hidden")
    assert load_config(tmp_path) is None
    text = capsys.readouterr().out
    for expected in ["model/resnet.yaml", "train.json", "lr: 0.01", "depth: 50", "blocks", "***"]:
        assert expected in text
    assert "hidden" not in text and "skip.py" not in text
    assert "secrets.yaml" not in text and ".private.yml" not in text


def test_color_and_types(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    path = tmp_path / "train.yml"
    path.write_text("epochs: 3")
    config = {"token": "hidden", "max_tokens": 8, "options": {}}
    job_path = tmp_path / "training.log"
    job = logging.FileHandler(job_path, encoding="utf-8")
    try:
        job.name = "file"
        monkeypatch.setattr(logging.getLogger(), "handlers", [job])
        load_config(path)
        load_config(config)
        load_config(argparse.Namespace(amp=True))
    finally:
        job.close()
    plain = job_path.read_text(encoding="utf-8")
    assert plain.count("🧾 CONFIG") == 3 and "max_tokens" in plain
    assert "hidden" not in plain and "\x1b" not in plain
    raw = capsys.readouterr().out
    assert "\x1b[" in raw
    text = re.sub(r"\x1b\[[\d;]*m", "", raw)
    assert "CONFIG\n└── epochs\n    └── 3" in text
    assert "CONFIG\n└── amp\n    └── True" in text
    assert "├── max_tokens\n│   └── 8" in text
    assert "hidden" not in text and config["token"] == "hidden"


def test_config_yaml_layout(tmp_path, capsys):
    config = {
        "data": {"batch_size": 128, "columns": {"fold": None}, "transforms": [{"p": 0.5}]},
        "model": {"_target_": "timm.create_model", "pretrained": False},
        "ckpt_path": None,
        "tags": [],
    }
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    load_config(config)
    load_config(path)
    expected = """🧾 CONFIG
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
    output = "\n".join(line.rstrip() for line in capsys.readouterr().out.splitlines())
    assert output == f"{expected}\n{expected}"


def test_config_rejects_bad_inputs(tmp_path):
    with pytest.raises(ValueError):
        load_config(tmp_path)
    bad = tmp_path / "weights.pt"
    bad.touch()
    with pytest.raises(ValueError):
        load_config(bad)
    path = tmp_path / "cfg.yaml"
    path.write_text("!!python/object:dummy {}")
    with pytest.raises(yaml.YAMLError):
        load_config(path)
    path.write_text("&a [*a]")
    with pytest.raises(ValueError, match="Circular"):
        load_config(path)
