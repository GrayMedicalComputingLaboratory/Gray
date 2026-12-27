import pytest
import torch
from torch import nn

from grayai.callbacks import SWA
from grayai.checkpoint import SaveCheckpoint


def setup_run():
    model = nn.Linear(1, 1, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    swa = SWA(model, opt, start_epoch=2, swa_lr=0.01, anneal_epochs=3)
    return model, opt, swa


def test_average_and_schedule():
    model, opt, swa = setup_run()
    with pytest.raises(RuntimeError):
        swa.finalize()
    assert not swa.step(1)
    assert swa.swa_model is None and opt.param_groups[0]["lr"] == 0.1
    for epoch, weight in enumerate([2.0, 4.0, 9.0], 2):
        with torch.no_grad():
            model.weight.fill_(weight)
        opt.step()
        assert swa.step(epoch)
    with pytest.raises(ValueError):
        swa.step(4)
    averaged = swa.finalize()
    assert averaged.weight.item() == pytest.approx(5.0)
    assert model.training and not averaged.training and model.weight.item() == 9
    assert opt.param_groups[0]["lr"] == pytest.approx(0.01)


def test_refresh_bn():
    model = nn.BatchNorm1d(2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    swa = SWA(model, opt, start_epoch=0, swa_lr=0.01)
    opt.step()
    swa.step(0)
    with pytest.raises(ValueError, match="train_loader"):
        swa.finalize()
    batch = torch.tensor([[2.0, 3.0], [4.0, 7.0]])
    averaged = swa.finalize([(batch, None)])
    torch.testing.assert_close(averaged.running_mean, batch.mean(0))
    torch.testing.assert_close(model.running_mean, torch.zeros(2))
    assert not averaged.training


@pytest.mark.parametrize("cut", [1, 3])
def test_resume(tmp_path, cut):
    def train(model, opt, swa, epoch):
        opt.zero_grad()
        model(torch.ones(1, 1)).sum().backward()
        opt.step()
        swa.step(epoch)

    model, opt, swa = setup_run()
    for epoch in range(cut + 1):
        train(model, opt, swa, epoch)
    saver = SaveCheckpoint(tmp_path, format="ckpt")
    paths = saver.save(model, epoch=cut, score=0.8, optimizer=opt, swa_model=swa)
    state = torch.load(paths["last"], weights_only=True)
    net, optimizer, resumed = setup_run()
    net.load_state_dict(state["model"])
    resumed.load_state_dict(state["swa_model"])
    optimizer.load_state_dict(state["optimizer"])
    for epoch in range(cut + 1, 6):
        train(model, opt, swa, epoch)
        train(net, optimizer, resumed, epoch)
        assert opt.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    torch.testing.assert_close(swa.finalize().state_dict(), resumed.finalize().state_dict())
    assert resumed.swa_model.n_averaged.item() == 4


def test_invalid_config_and_state():
    model, opt, swa = setup_run()
    for start, lr in [(-1, 0.1), (False, 0.1), (1, float("nan")), (2, 0)]:
        with pytest.raises(ValueError):
            SWA(model, opt, start_epoch=start, swa_lr=lr)
    for change in ({"start_epoch": 0}, {"last_epoch": -2}, {"last_epoch": 3}):
        with pytest.raises(ValueError):
            swa.load_state_dict({**swa.state_dict(), **change})
