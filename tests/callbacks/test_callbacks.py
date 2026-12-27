from unittest.mock import Mock

import pytest

import grayai.callbacks as c


@pytest.mark.parametrize(
    "kwargs",
    [
        {"patience": -1},
        {"patience": True},
        {"mode": "up"},
        {"min_delta": -1},
        {"min_delta": False},
    ],
)
def test_bad_options(kwargs):
    with pytest.raises((ValueError, TypeError)):
        c.EarlyStopping(**kwargs)


def test_stop():
    cb = c.EarlyStopping(mode="max", patience=1, min_delta=1)
    assert [cb.step(v) for v in [1, 2, 4, 4, 4]] == [False, False, False, False, True]
    for v in [False, float("nan")]:
        with pytest.raises((ValueError, TypeError)):
            cb.step(v)
    for k, v in [
        ("best_step", -1),
        ("stopped", 1),
        ("num_bad_steps", -1),
        ("best_value", float("inf")),
    ]:
        with pytest.raises(ValueError):
            cb.load_state_dict({**cb.state_dict(), k: v})


def test_early_stop_notice(caplog):
    cb = c.EarlyStopping(patience=1, mode="min")
    for _ in range(2):
        assert not cb.step(1.0)
        assert not cb.step(1.0)
        assert not caplog.messages
        assert cb.step(1.0)
        assert caplog.messages == ["⛔️ Early stopping triggered"]
        caplog.clear()
        assert cb.step(1.0)
        assert not caplog.messages
        cb.reset()


def test_timer():
    t = c.Timer(iter([1.0, 2.0]).__next__)
    with pytest.raises(RuntimeError):
        t.stop()
    t.start()
    assert t.stop() == 1


def test_logging(tmp_path):
    logger = c.CSVLogger(tmp_path / "log.csv")
    for i in range(2):
        logger.log(i, {"x": 1.0})
    assert len(logger.path.read_text().splitlines()) == 3
    with pytest.raises(ValueError):
        logger.log(2, {"y": 0.0})
    writer = Mock()
    tb = c.TensorBoardLogger(writer=writer)
    tb.log(0, {"x": 1.0})
    tb.close()
    writer.close.assert_not_called()
    c.WandBLogger(writer).log(0, {"x": 1.0})
    writer.log.assert_called_once_with({"x": 1.0}, step=0)
