import pytest
import torch

from grayai.utils import AverageMeter, freeze, unfreeze


def test_tracking():
    meter = AverageMeter()
    meter.update(torch.tensor(3.0, requires_grad=True), 2)
    meter.update(6)
    assert (meter.val, meter.sum, meter.count, meter.avg) == (6, 12, 3, 4)
    meter.reset()
    assert meter.compute() == 0
    with pytest.raises(ValueError):
        meter.update(float("nan"))
    with pytest.raises(ValueError):
        meter.update(4, 0)


def test_freeze_discards_stale_grads():
    m = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(m.parameters())
    m(torch.ones(1, 2)).sum().backward()
    weight = m.weight.detach().clone()
    assert freeze(m) is m and m.training
    optimizer.step()
    assert torch.equal(m.weight, weight)
    assert all(p.grad is None and not p.requires_grad for p in m.parameters())
    assert unfreeze(m) is m
    assert all(p.requires_grad for p in m.parameters())
