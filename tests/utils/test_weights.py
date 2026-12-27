import pytest
import torch

from grayai.callbacks import EMA, SWA
from grayai.checkpoint import SaveCheckpoint, load_weights, resume_training


@pytest.mark.parametrize("wrapper", ["model", "state_dict", "model_state_dict"])
def test_wrapped_weights(wrapper):
    net = torch.nn.Linear(2, 1)
    state = {"module._orig_mod." + k: torch.ones_like(v) for k, v in net.state_dict().items()}
    assert not any(load_weights(net, {wrapper: state}).values())
    assert all(p.eq(1).all() for p in net.parameters())
    assert "module._orig_mod.weight" in state


def test_partial_weights(tmp_path):
    net = torch.nn.Linear(2, 1)
    before = net.weight.detach().clone()
    path = tmp_path / "best.pt"
    torch.save({"weight": torch.zeros_like(net.weight), "bias": torch.ones(3)}, path)
    with pytest.raises(ValueError, match="mismatched"):
        load_weights(net, path)
    torch.testing.assert_close(net.weight, before)
    assert load_weights(net, path, strict=False)["mismatched"] == ["bias"]
    assert net.weight.eq(0).all()
    with pytest.raises(ValueError, match="compatible"):
        load_weights(net, {"other": torch.ones(1)}, strict=False)


def test_resume(tmp_path):
    def init():
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        return model, dict(
            optimizer=opt,
            scheduler=torch.optim.lr_scheduler.StepLR(opt, 1),
            ema_model=EMA(model, decay=0.9),
            swa_model=SWA(model, opt, start_epoch=1, swa_lr=0.01),
            scaler=torch.amp.GradScaler("cpu", init_scale=16),
        )

    def step(model, parts, epoch):
        opt = parts["optimizer"]
        opt.zero_grad()
        scaler = parts["scaler"]
        scaler.scale(model(torch.ones(1, 2)).sum()).backward()
        scaler.step(opt)
        scaler.update()
        parts["ema_model"].step()
        if not parts["swa_model"].step(epoch):
            parts["scheduler"].step()

    model, parts = init()
    saver = SaveCheckpoint(tmp_path, format="ckpt")
    for epoch, score in enumerate([0.9, 0.7]):
        step(model, parts, epoch)
        saver.save(model, epoch=epoch, score=score, **parts)
    other, restored = init()
    restored["scaler"] = torch.amp.GradScaler("cpu", init_scale=64)
    new = SaveCheckpoint(tmp_path, format="ckpt")
    start = resume_training(other, tmp_path / "last.ckpt", checkpoint=new, **restored)
    assert start == 2 and new.best_epoch == 0 and new.best_score == 0.9
    assert restored["scaler"].get_scale() == 16
    assert parts["scheduler"].state_dict() == restored["scheduler"].state_dict()
    step(model, parts, start)
    step(other, restored, start)
    torch.testing.assert_close(model.state_dict(), other.state_dict())
    for name in ("ema_model", "swa_model", "optimizer"):
        original = parts[name].state_dict()
        resumed = restored[name].state_dict()
        tensors = "state" if name == "optimizer" else "model"
        torch.testing.assert_close(original.pop(tensors), resumed.pop(tensors))
        assert original == resumed


def test_resume_missing_state(tmp_path):
    model = torch.nn.Linear(2, 1)
    state = {"model": model.state_dict(), "epoch": 3}
    with pytest.raises(ValueError, match="epoch"):
        resume_training(model, model.state_dict())
    with pytest.raises(ValueError, match="optimizer"):
        resume_training(model, state, optimizer=torch.optim.Adam(model.parameters()))
    with pytest.raises(ValueError, match="mode"):
        resume_training(model, state, checkpoint=SaveCheckpoint(tmp_path))
    assert resume_training(model, state) == 4


def test_custom_component_round_trip(tmp_path):
    class Average:
        def __init__(self, value):
            self.value = value

        def state_dict(self):
            return {"value": self.value}

        def load_state_dict(self, state):
            self.value = state["value"]

    model = torch.nn.Linear(1, 1)
    saver = SaveCheckpoint(tmp_path, format="ckpt")
    paths = saver.save(model, epoch=1, score=0.8, ema_model=Average(12), swa_model=Average(23))
    ema, swa = Average(0), Average(0)
    resume_training(model, paths["last"], ema_model=ema, swa_model=swa)
    assert (ema.value, swa.value) == (12, 23)


def test_invalid_best_state_leaves_model_untouched(tmp_path):
    model = torch.nn.Linear(1, 1, bias=False)
    before = model.weight.detach().clone()
    saver = SaveCheckpoint(tmp_path)
    state = {
        **saver.state_dict(),
        "model": {"weight": before + 1},
        "epoch": 1,
        "best_score": 0.8,
        "best_epoch": -1,
    }
    with pytest.raises(ValueError, match="epoch"):
        resume_training(model, state, checkpoint=saver)
    torch.testing.assert_close(before, model.weight)
    assert saver.best_score is None
