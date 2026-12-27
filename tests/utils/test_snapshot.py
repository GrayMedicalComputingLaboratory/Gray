import logging
from importlib import import_module
from unittest.mock import patch

import pytest

from grayai.utils import snapshot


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
    with patch.object(
        import_module("grayai.utils.snapshot"), "copy2", side_effect=OSError("disk full")
    ):
        with pytest.raises(OSError, match="disk full"):
            snapshot(tmp_path, tmp_path)
    assert list(tmp_path.iterdir()) == [path]
    snapshot(tmp_path, tmp_path)
    second = snapshot(tmp_path, tmp_path)
    assert list(second.iterdir()) == [second / "test.py"]
