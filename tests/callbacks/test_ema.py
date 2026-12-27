import pytest
import torch
from torch import nn

from grayai.callbacks import EMA, SWA
from grayai.checkpoint import SaveCheckpoint


def test_ema_uses_initial_weights_and_leaves_training_model_alone():
    model = nn.Linear(1, 1, bias=False)
    nn.init.constant_(model.weight, 2)
    ema = EMA(model, decay=0.75)
    averaged = ema.finalize()
    assert averaged.weight.item() == 2
    for current, expected in [(6, 3), (11, 5)]:
        nn.init.constant_(model.weight, current)
        ema.step()
        assert averaged.weight.item() == pytest.approx(expected)
        assert model.weight.item() == current
    assert model.training and model.weight.requires_grad
    assert not averaged.training and not averaged.weight.requires_grad
    assert list(averaged.state_dict()) == ["weight"]


def test_ema_copies_batchnorm_buffers():
    model = nn.BatchNorm1d(2)
    ema = EMA(model)
    model(torch.tensor([[2.0, 3.0], [4.0, 7.0]]))
    ema.step()
    averaged = ema.finalize()
    torch.testing.assert_close(dict(averaged.named_buffers()), dict(model.named_buffers()))
    model.reset_running_stats()
    assert averaged.num_batches_tracked.item() == 1


def test_ema_resume_alongside_swa(tmp_path):
    def setup():
        net = nn.Linear(2, 1)
        opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
        return net, opt, EMA(net, decay=0.8), SWA(net, opt, start_epoch=0, swa_lr=0.01)

    def train(net, opt, ema, swa, epoch):
        for _ in range(2):
            opt.zero_grad()
            net(torch.ones(1, 2)).square().mean().backward()
            opt.step()
            ema.step()
        swa.step(epoch)

    model, optimizer, ema, swa = setup()
    train(model, optimizer, ema, swa, 0)
    paths = SaveCheckpoint(tmp_path, format="ckpt").save(
        model, epoch=0, score=0.8, optimizer=optimizer, ema_model=ema, swa_model=swa
    )
    state = torch.load(paths["last"], weights_only=True)
    net, opt, resumed, resumed_swa = setup()
    net.load_state_dict(state["model"])
    resumed.load_state_dict(state["ema_model"])
    resumed_swa.load_state_dict(state["swa_model"])
    opt.load_state_dict(state["optimizer"])
    train(model, optimizer, ema, swa, 1)
    train(net, opt, resumed, resumed_swa, 1)
    torch.testing.assert_close(ema.state_dict(), resumed.state_dict())
    torch.testing.assert_close(swa.finalize().state_dict(), resumed_swa.finalize().state_dict())


def test_ema_validation(tmp_path):
    model = nn.Linear(1, 1)
    for decay in (-0.1, 1.0, True, float("nan")):
        with pytest.raises(ValueError, match="decay"):
            EMA(model, decay=decay)
    ema = EMA(model)
    with pytest.raises(ValueError, match="decay"):
        ema.load_state_dict(EMA(model, decay=0).state_dict())
    with pytest.raises(ValueError, match="ckpt"):
        SaveCheckpoint(tmp_path).save(model, epoch=0, score=0.8, ema_model=ema)
