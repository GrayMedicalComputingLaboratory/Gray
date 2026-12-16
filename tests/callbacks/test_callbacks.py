from unittest.mock import Mock

import pytest
import torch

import grayai.callbacks as c
from grayai.io import load_checkpoint


def test_manager():
    order = []

    class Listener(c.Callback):
        def on_validation_end(self, **event):
            order.append(self.priority)

    manager = c.CallbackManager()
    for i in [1, 3]:
        listener = Listener()
        listener.priority = i
        manager.add(str(i), listener)
    manager.add("stop", c.EarlyStopping(patience=0), event="on_validation_end")
    assert not manager.emit("on_validation_end", value=1.0)["stop"]
    assert order == [3, 1]
    snapshot = manager.state_dict()
    assert manager.emit("on_validation_end", value=1.0)["stop"]
    assert manager.emit("on_validation_end", value=0.5)["stop"]
    manager.load_state_dict(snapshot)
    assert not manager.emit("on_validation_end", value=0.5)["stop"]
    with pytest.raises(ValueError):
        manager.add("stop", listener)
    with pytest.raises(ValueError):
        manager.load_state_dict({})
    snapshot["stop"]["patience"] = 4
    with pytest.raises(ValueError):
        manager.load_state_dict(snapshot)
    assert manager.state_dict()["stop"]["best_value"] == 0.5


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
    cb = c.ModelCheckpoint(tmp_path)
    old = cb.step(2, 0, dict)
    assert cb.step(3, 1, dict) is None
    with pytest.raises(OSError):
        cb.step(1, 2, Mock(side_effect=OSError()))
    assert old.exists()
    cb.load_state_dict(cb.state_dict())
    assert load_checkpoint(cb.step(1, 2, dict))["step"] == 2
    assert not old.exists()
    backup = c.OnExceptionCheckpoint(tmp_path / "oops.pt", Mock(side_effect=OSError()))
    with pytest.raises(RuntimeError, match="original"), backup.capture(dict, step=3):
        raise RuntimeError("original")
    assert isinstance(backup.save_error, OSError)


@pytest.mark.parametrize("factory", [c.ModelEMACallback, c.SWACallback])
def test_resume(factory):
    a = factory(start=1, every=2)
    assert not a.step({}, 0)
    assert a.step({"w": torch.tensor(2.0)}, 1)
    b = factory(start=1, every=2)
    b.load_state_dict(a.state_dict())
    for item in (a, b):
        assert not item.step({}, 2, skipped=True)
        assert item.step({"w": torch.tensor(4.0)}, 3)
    assert a.average.values == b.average.values
    b.reset()
    assert b.last == -1


def test_manager_averages_and_monitors_real_updates():
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
    manager = c.CallbackManager()
    ema = c.ModelEMACallback(decay=0.75)
    swa = c.SWACallback()
    manager.add("ema", ema, event="on_update")
    manager.add("swa", swa, event="on_update")
    manager.add("grad", c.GradientMonitor(), event="on_backward")
    manager.add("lr", c.LearningRateMonitor(), event="on_step_start")
    for index in range(2):
        optimizer.zero_grad()
        model(torch.tensor([[2.0]])).sum().backward()
        grad = manager.emit("on_backward", named=model.named_parameters())
        assert grad == {"grad": {"weight": 2.0}}
        assert manager.emit("on_step_start", optimizer=optimizer) == {"lr": {"group_0": 0.25}}
        optimizer.step()
        manager.emit("on_update", state=model.state_dict(), index=index)
    assert ema.average.values["weight"].item() == pytest.approx(0.375)
    assert swa.average.values["weight"].item() == pytest.approx(0.25)


def test_monitors():
    param = torch.nn.Parameter(torch.ones(1))
    assert c.GradientMonitor().step([("x", param)]) == {"x": None}
    assert c.LearningRateMonitor().step(torch.optim.SGD([param], lr=0.1)) == {"group_0": 0.1}
    t = c.Timer(iter([1.0, 2.0]).__next__)
    with pytest.raises(RuntimeError):
        t.stop()
    t.start()
    assert t.stop() == 1
    assert c.TerminateOnNaN().step(float("inf"))
    with pytest.raises(FloatingPointError):
        c.TerminateOnNaN().step(float("nan"), raise_error=True)
    p = Mock()
    cb = c.ProfilerCallback(p, 1, 3)
    for i in range(4):
        cb.step(i)
    p.start.assert_called_once()
    p.stop.assert_called_once()
    p.step.assert_called_once()
    assert c.BatchSizeFinder().find(lambda n: n <= 11)[0] == 11
    assert c.GradientAccumulationScheduler({0: 1, 2: 4}).step(3) == 4
    assert c.DeviceStatsMonitor(every=2).step(1) is None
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
