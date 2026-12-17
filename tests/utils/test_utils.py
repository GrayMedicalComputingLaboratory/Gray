import logging
import os
import subprocess
import sys

import grayai.utils as utils
from grayai.utils import activate_env


def test_default_env(tmp_path, monkeypatch, caplog):
    assert utils.__all__ == ["activate_env", "log_config", "parse_args", "snapshot"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GRAYAI_TEST_A", raising=False)
    monkeypatch.setenv("GRAYAI_TEST_B", "existing")
    (tmp_path / ".env").write_text(
        '# sample\nexport GRAYAI_TEST_A="value #1"\nGRAYAI_TEST_B=ignored\nGRAYAI_BARE\n',
        encoding="utf-8-sig",
    )
    with caplog.at_level(logging.INFO, logger="grayai.env"):
        assert activate_env() == 1
        assert activate_env() == 0
    assert os.environ["GRAYAI_TEST_A"] == "value #1"
    assert os.environ["GRAYAI_TEST_B"] == "existing"
    assert "✅ .env | loaded 1 | kept 1 existing" in caplog.text
    assert "GRAYAI_TEST" not in caplog.text and "value #1" not in caplog.text


def test_select_override_and_literal_values(tmp_path, monkeypatch):
    path = tmp_path / "run.env"
    path.write_text("GRAYAI_TEST_A=\nGRAYAI_TEST_B=$(echo hello)\n", encoding="utf-8")
    monkeypatch.setenv("GRAYAI_TEST_A", "old")
    monkeypatch.delenv("GRAYAI_TEST_B", raising=False)
    assert activate_env(path, keys="GRAYAI_TEST_A", override=True) == 1
    assert os.environ["GRAYAI_TEST_A"] == ""
    assert "GRAYAI_TEST_B" not in os.environ
    assert activate_env(path, keys=["GRAYAI_TEST_B"]) == 1
    assert os.environ["GRAYAI_TEST_B"] == "$(echo hello)"


def test_missing_file(tmp_path, caplog):
    assert activate_env(tmp_path / "missing.env") == 0
    assert "⚠️ missing.env" in caplog.text


def test_no_logging_configuration(tmp_path):
    (tmp_path / ".env").write_text("GRAYAI_TEST_A=demo\n", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import logging; from grayai.utils import activate_env; "
            "activate_env(); assert not logging.getLogger().handlers",
        ],
        cwd=tmp_path,
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        encoding="utf-8",
        check=True,
    )
    assert result.stderr.count("✅") == 1
    assert "demo" not in result.stderr
