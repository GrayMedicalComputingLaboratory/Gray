from unittest.mock import patch

import pytest
import torch
from torch.optim.swa_utils import SWALR, AveragedModel

from grayai.callbacks import SaveCheckpoint
from grayai.utils import load_weights


def test_save_strategy_keyword(tmp_path):
    assert SaveCheckpoint(tmp_path).save_strategy == "best_last"
    with pytest.raises(TypeError, match="strategy"):
        SaveCheckpoint(tmp_path, strategy="all")
    with pytest.raises(ValueError, match="save_strategy"):
        SaveCheckpoint(tmp_path, save_strategy="invalid")


@pytest.mark.parametrize("save_strategy", ["best_last", "all"])
@pytest.mark.parametrize("format", ["pt", "pkl", "ckpt", "torchscript"])
def test_files(tmp_path, save_strategy, format):
    saver = SaveCheckpoint(tmp_path, save_strategy=save_strategy, format=format)
    assert saver.mode == "max"
    model = torch.nn.Linear(1, 1, bias=False)
    for epoch, score in enumerate([0.3, 0.6, 0.6, 0.4]):
        with torch.no_grad():
            model.weight.fill_(epoch)
        paths = saver.save(model, epoch=epoch, score=score)
        assert ("best" in paths) == (epoch < 2)
        assert ("epoch" in paths) == (save_strategy == "all")
        assert model.training
    expected = {"best": 1, "last": 3}
    if save_strategy == "all":
        expected.update({f"epoch-{i}": i for i in range(4)})
    assert {p.name for p in tmp_path.iterdir()} == {f"{k}.{format}" for k in expected}
    for key, epoch in expected.items():
        path = tmp_path / f"{key}.{format}"
        if format == "torchscript":
            scripted = torch.jit.load(str(path))
            assert not scripted.training
            assert scripted(torch.ones(1, 1)).item() == epoch
        else:
            state = torch.load(path, weights_only=True)
            if format == "ckpt":
                assert state["epoch"] == epoch
                state = state["model"]
            assert state["weight"].item() == epoch


def test_pkl_round_trip(tmp_path):
    model = torch.nn.Linear(2, 1)
    saver = SaveCheckpoint(tmp_path, format="pkl")
    paths = saver.save(model, epoch=1, score=0.9)
    restored = torch.nn.Linear(2, 1)
    load_weights(restored, paths["best"])
    torch.testing.assert_close(restored.state_dict(), model.state_dict())


@pytest.mark.parametrize("save_strategy", ["best_last", "all"])
def test_resume_swa(tmp_path, save_strategy):
    def setup():
        model = torch.nn.Linear(1, 1, bias=False)
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        return model, opt, SWALR(opt, swa_lr=0.01), AveragedModel(model)

    model, opt, lr, swa = setup()
    save = SaveCheckpoint(tmp_path, format="ckpt", save_strategy=save_strategy, mode="min")
    for epoch, score in enumerate([0.2, 0.6]):
        opt.zero_grad()
        model(torch.ones(1, 1)).sum().backward()
        opt.step()
        swa.update_parameters(model)
        lr.step()
        save.save(model, epoch=epoch, score=score, optimizer=opt, scheduler=lr, swa_model=swa)

    state = torch.load(tmp_path / "last.ckpt", weights_only=True)
    resumed = SaveCheckpoint(tmp_path, format="ckpt", save_strategy=save_strategy, mode="min")
    resumed.load_state_dict(state)
    restored = setup()
    for obj, key in zip(restored, ("model", "optimizer", "scheduler", "swa_model"), strict=True):
        obj.load_state_dict(state[key])
    for net, optimizer, scheduler, avg in [(model, opt, lr, swa), restored]:
        optimizer.zero_grad()
        net(torch.ones(1, 1)).sum().backward()
        optimizer.step()
        avg.update_parameters(net)
        scheduler.step()
    assert restored[3].n_averaged.item() == 3
    torch.testing.assert_close(restored[3].state_dict(), swa.state_dict())
    assert restored[2].get_last_lr() == lr.get_last_lr()
    assert "best" not in resumed.save(restored[0], epoch=2, score=0.4, swa_model=restored[3])
    assert resumed.best_epoch == 0


def test_save_failure(tmp_path):
    model = torch.nn.Linear(1, 1)
    saver = SaveCheckpoint(tmp_path)
    saver.load_state_dict(saver.state_dict())
    saver.save(model, epoch=1, score=0.5)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with patch("torch.save", side_effect=OSError()), pytest.raises(OSError):
        saver.save(model, epoch=2, score=0.8)
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert saver.best_score == 0.5
    with pytest.raises(ValueError):
        saver.save(model, epoch=3, score=0.9, swa_model=AveragedModel(model))
    with pytest.raises(ValueError):
        saver.save(model, epoch=-1, score=0.4)
