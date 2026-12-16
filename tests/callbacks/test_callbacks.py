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


def test_checkpoint(tmp_path):
    def write(path, state, *, step):
        path.write_text(str(step))

    cb = c.ModelCheckpoint(tmp_path, writer=write)
    old = cb.step(2, 0, dict)
    assert cb.step(3, 1, dict) is None
    with pytest.raises(OSError):
        cb.step(1, 2, Mock(side_effect=OSError()))
    assert old.exists()
    cb.load_state_dict(cb.state_dict())
    assert cb.step(1, 2, dict).read_text() == "2"
    assert not old.exists()
    backup = c.OnExceptionCheckpoint(tmp_path / "oops.pt", Mock(side_effect=OSError()))
    with pytest.raises(RuntimeError, match="original"), backup.capture(dict, step=3):
        raise RuntimeError("original")
    assert isinstance(backup.save_error, OSError)


def test_exception_save(tmp_path):
    writer = Mock()
    path = tmp_path / "interrupted.pt"
    backup = c.OnExceptionCheckpoint(path, writer)
    with pytest.raises(RuntimeError, match="interrupted"), backup.capture(dict, step=4):
        raise RuntimeError("interrupted")
    writer.assert_called_once_with(path, {}, step=4)
    assert backup.save_error is None


def test_timer_and_profiler():
    t = c.Timer(iter([1.0, 2.0]).__next__)
    with pytest.raises(RuntimeError):
        t.stop()
    t.start()
    assert t.stop() == 1
    p = Mock()
    cb = c.Profiler(p, 1, 3)
    for i in range(4):
        cb.step(i)
    p.start.assert_called_once()
    p.stop.assert_called_once()
    p.step.assert_called_once()
    bar = c.ProgressBar(enabled=False)
    bar.step(1)
    bar.close()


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
