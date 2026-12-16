import pytest

import grayai.callbacks as c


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
