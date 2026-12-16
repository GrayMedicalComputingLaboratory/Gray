from contextlib import closing
from unittest.mock import Mock, call

import pytest

from grayai.callbacks import SwanLabLogger


def test_shared_step_and_borrowed_run(monkeypatch):
    sdk = Mock(side_effect=AssertionError("unexpected SDK import"))
    monkeypatch.setattr("grayai.callbacks.logging.optional", sdk)
    run = Mock()
    validation = {"epoch": 1, "val/dice": 0.91}
    with closing(SwanLabLogger(run)) as logger:
        logger.log(10, {"epoch": 1, "train/loss": 0.21})
        logger.log(10, validation)
        logger.log(10, {"epoch": 1})
        logger.log(20, {"train/loss": 0.12})
        logger.log(20, {"epoch": 2, "val/dice": 0.94})
    assert validation == {"epoch": 1, "val/dice": 0.91}
    assert run.log.call_args_list == [
        call({"epoch": 1, "train/loss": 0.21}, step=10),
        call({"val/dice": 0.91}, step=10),
        call({"train/loss": 0.12}, step=20),
        call({"epoch": 2, "val/dice": 0.94}, step=20),
    ]
    run.finish.assert_not_called()
    with pytest.raises(ValueError):
        SwanLabLogger(run, project="other")


@pytest.mark.parametrize("options", [{}, {"mode": "online"}])
def test_owned_run(monkeypatch, options):
    optional = Mock()
    monkeypatch.setattr("grayai.callbacks.logging.optional", optional)
    logger = SwanLabLogger(project="GrayAI", name="fold1", **options)
    optional.assert_called_once_with("swanlab", "swanlab")
    optional.return_value.init.assert_called_once_with(
        project="GrayAI", name="fold1", mode=options.get("mode", "offline")
    )
    logger.close()
    logger.close()
    logger.run.finish.assert_called_once_with()
    with pytest.raises(RuntimeError, match="closed"):
        logger.log(0, {"loss": 1.0})


def test_offline_run(tmp_path):
    pytest.importorskip("swanlab")
    with closing(SwanLabLogger(project="GrayAI", name="fold1", log_dir=str(tmp_path))) as logger:
        logger.log(10, {"epoch": 1, "train/loss": 0.21})
        logger.log(10, {"epoch": 1, "val/dice": 0.91})
    assert any(path.stat().st_size for path in tmp_path.rglob("*.swanlab"))
