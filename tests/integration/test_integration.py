import pytest

import grayai.callbacks as c
from grayai.evaluation import calibrate, confidence_interval


def test_calibration():
    pytest.importorskip("sklearn")
    assert calibrate([0, 1], [0, 1], [0.5], fit_ids=["a", "b"], query_ids=["c"]) == pytest.approx(
        [0.5]
    )
    assert confidence_interval([1.0, 2.0, 3.0])[0] < 2


def test_providers(tmp_path):
    pytest.importorskip("tensorboard")
    tb = c.TensorBoardLogger(str(tmp_path))
    tb.log(1, {"x": 0.3})
    tb.close()
    assert list(tmp_path.glob("events*"))


def test_optional():
    pytest.importorskip("rich")
    bar = c.ProgressBar(total=1)
    bar.step(1)
    bar.close()
    pytest.importorskip("psutil")
    assert c.DeviceStatsMonitor().step(0)["rss"] > 0
    pytest.importorskip("graphviz")
    from grayai.visualization import graph

    assert "a -> b" in graph([("a", "b")]).source
