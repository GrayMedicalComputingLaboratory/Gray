import pytest
import torch

import grayai.inference as g


def test_tta():
    x = torch.arange(12.0).reshape(1, 2, 2, 3)
    assert torch.allclose(g.tta(lambda a: a, x), x)
    assert torch.allclose(g.ModelEnsemble([lambda a: a, lambda a: 2 * a])(x), x * 1.5)
    assert torch.equal(g.predict_batch(lambda a: a, x), x)
    assert g.vote(torch.tensor([[1], [0]])).item() == 0
    with pytest.raises(ValueError):
        g.tta(lambda a: a, x, [(lambda a: a, None)])
    assert torch.is_grad_enabled()


def test_weighted_blend():
    a, b = torch.tensor([1.0]), torch.tensor([3.0])
    assert g.blend([a, b], space="values", weights=[1, 3]).item() == 2.5
    with pytest.raises(ValueError):
        g.blend([a], space="values", weights=[0])
