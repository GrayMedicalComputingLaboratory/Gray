import pytest
import torch

import grayai.losses as l


def test_losses():
    x = torch.tensor([[1.0, 2.0]], requires_grad=True, dtype=torch.double)
    y = torch.tensor([1])
    assert torch.allclose(l.FocalLoss(0)(x, y), torch.nn.functional.cross_entropy(x, y))
    assert torch.autograd.gradcheck(lambda z: l.FocalLoss()(z, y), (x,))
    assert l.DiceLoss()(torch.zeros(1, 1, 2), torch.ones(1, 1, 2)) == pytest.approx(0.25)
    box = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    assert l.giou_loss(box, box) == 0
    assert l.giou_loss(box[:0], box[:0]) == 0
    assert l.triplet_loss(x, x, -x) == 0
    assert l.contrastive_loss(x, x) == 0
    assert l.reduce_loss(x, weight=torch.zeros_like(x)) == 0
    assert l.reduce_loss(x, reduction="none") is x
    assert l.reduce_loss(x, reduction="sum") == 3
    total = l.combine_losses({"a": x.sum()}, {"a": 2})
    assert total == 6
    m = l.MultiTaskLoss(2)
    m(x[0]).backward()
    assert m.log_variance.grad is not None
    with pytest.raises(ValueError):
        l.giou_loss(box, box * 0)
