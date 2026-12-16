import random

import pytest
import torch
from torch import nn

from grayai import seed_everything
from grayai.io import load_pretrained, resume_training, save_checkpoint, training_state


def test_pretrained(tmp_path):
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    state = {
        "module._orig_mod.0.weight": torch.ones(2, 2),
        "1.bias": torch.zeros(3),
        "unknown": torch.ones(1),
    }
    path = tmp_path / "weights.pt"
    torch.save({"state_dict": state}, path)
    bias = model[1].bias.detach().clone()
    assert load_pretrained(model, path) == {
        "loaded": ["0.weight"],
        "missing": ["0.bias", "1.weight"],
        "mismatched": ["1.bias"],
        "unexpected": ["unknown"],
    }
    assert torch.equal(model[1].bias, bias) and torch.all(model[0].weight == 1)
    with pytest.raises(ValueError, match="no compatible"):
        load_pretrained(model, {"unused": torch.ones(1)})
    with pytest.raises(ValueError, match="duplicate"):
        load_pretrained(model, {**state, "0.weight": torch.zeros(2, 2)})


def test_resume_next_update(tmp_path):
    def setup(seed):
        g = seed_everything(seed)
        m = nn.Sequential(nn.Dropout(), nn.Linear(4, 1))
        opt = torch.optim.AdamW(m.parameters())
        schedule = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
        return m, opt, dict(scheduler=schedule, scaler=torch.amp.GradScaler("cpu"), generator=g)

    def advance(m, opt, parts):
        opt.zero_grad()
        x = torch.randn(4, 4, generator=parts["generator"]) + random.random()
        scaler = parts["scaler"]
        scaler.scale(m(x).square().mean()).backward()
        scaler.step(opt)
        scaler.update()
        parts["scheduler"].step()

    path = tmp_path / "train.pt"
    model, optimizer, parts = setup(42)
    advance(model, optimizer, parts)
    save_checkpoint(path, training_state(model, optimizer, epoch=1, **parts), step=10)
    advance(model, optimizer, parts)
    other, opt, restored = setup(99)
    with pytest.raises(ValueError, match="scheduler"):
        resume_training(path, other, opt)
    assert resume_training(path, other, opt, **restored) == {"epoch": 1, "step": 10}
    advance(other, opt, restored)
    for p, q in zip(model.parameters(), other.parameters(), strict=True):
        assert torch.equal(p, q)
    for name in ("scheduler", "scaler"):
        assert parts[name].state_dict() == restored[name].state_dict()
    assert optimizer.param_groups[0]["lr"] == opt.param_groups[0]["lr"]
    assert len(load_pretrained(other, path)["loaded"]) == 2


def test_resume_numpy(tmp_path):
    np = pytest.importorskip("numpy")
    m = nn.Linear(1, 1)
    opt = torch.optim.SGD(m.parameters())
    path = tmp_path / "state.pt"
    np.random.standard_normal()
    save_checkpoint(path, training_state(m, opt, epoch=0))
    expected = np.random.standard_normal(5)
    resume_training(path, m, opt)
    assert np.array_equal(expected, np.random.standard_normal(5))
