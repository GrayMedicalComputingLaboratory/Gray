import pytest
import torch

from grayai.callbacks import EarlyStopping, ProgressBar
from grayai.checkpoint import SaveCheckpoint, resume_training


@pytest.mark.parametrize("mode, scores", [("max", [2, 3, 4, 4]), ("min", [4, 3, 2, 2])])
def test_shared_monitor(tmp_path, mode, scores):
    model = torch.nn.Linear(1, 1)
    stop = EarlyStopping(patience=1, mode=mode, min_delta=1)
    saver = SaveCheckpoint(tmp_path, mode=mode, min_delta=1, format="ckpt", save_strategy="all")
    for epoch, score in enumerate(scores):
        metric = torch.tensor([float(score)], requires_grad=True)
        assert not stop.step(metric)
        paths = saver.save(model, epoch=epoch, score=metric.squeeze())
        assert ("best" in paths) == (epoch in (0, 2))
        assert saver.best_epoch == stop.best_step
        assert saver.best_score == stop.best_value
        assert paths["epoch"].stem == f"epoch-{epoch}"
    assert stop.step(scores[-1])
    restored = SaveCheckpoint(tmp_path, mode=mode, min_delta=1)
    assert resume_training(model, tmp_path / "last.ckpt", checkpoint=restored) == 4
    assert restored.state_dict() == saver.state_dict()
    with pytest.raises(ValueError, match="min_delta"):
        resume_training(
            model, tmp_path / "last.ckpt", checkpoint=SaveCheckpoint(tmp_path, mode=mode)
        )


def test_defaults_and_legacy_state(tmp_path):
    saver = SaveCheckpoint(tmp_path)
    assert EarlyStopping(patience=0).mode == saver.mode == "max"
    saver.load_state_dict({"mode": "max", "best_score": 0.9, "best_epoch": 0})
    assert saver.best_epoch == 0
    saver.load_state_dict({"mode": "max", "best_score": None, "best_epoch": None})
    assert saver.best_score is None


@pytest.mark.parametrize(
    "value, error",
    [
        (True, TypeError),
        (torch.tensor(False), TypeError),
        (torch.tensor(1j), TypeError),
        (torch.tensor([]), ValueError),
        (torch.ones(2), ValueError),
        (torch.tensor(float("nan")), ValueError),
        (float("inf"), ValueError),
    ],
)
def test_invalid_metric(tmp_path, value, error):
    with pytest.raises(error):
        EarlyStopping(patience=0).step(value)
    with pytest.raises(error):
        SaveCheckpoint(tmp_path).save(torch.nn.Identity(), epoch=0, score=value)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("delta", [-1, float("inf"), float("nan")])
def test_invalid_threshold(tmp_path, delta):
    with pytest.raises(ValueError):
        SaveCheckpoint(tmp_path, min_delta=delta)
    with pytest.raises(ValueError):
        EarlyStopping(patience=1, min_delta=delta)


def test_invalid_display_epoch():
    with pytest.raises(ValueError, match="epoch"):
        ProgressBar().begin_epoch(-1, 5, 0.1)
