import pytest
import torch

import grayai.inference as g


def test_tta():
    x = torch.arange(12.0).reshape(1, 2, 2, 3)
    assert torch.allclose(g.spatial_tta(lambda a: a, x), x)
    assert torch.allclose(g.ModelEnsemble([lambda a: a, lambda a: 2 * a])(x), x * 1.5)
    assert torch.equal(g.predict_batch(lambda a: a, x), x)
    assert g.vote(torch.tensor([[1], [0]])).item() == 0
    with pytest.raises(ValueError):
        g.tta(lambda a: a, x, [(lambda a: a, None)])
    assert torch.is_grad_enabled()


def test_records(tmp_path):
    a = g.predictions(["a", "b"], torch.tensor([0.1, 0.2]), space="probabilities")
    b = g.predictions(["b", "a"], torch.tensor([0.4, 0.3]), space="probabilities")
    c = g.ensemble([a, b])
    path = tmp_path / "pred.pt"
    g.save_predictions(path, c)
    assert torch.allclose(g.load_predictions(path)["values"], torch.tensor([0.2, 0.3]))
    with pytest.raises(ValueError):
        g.ensemble([a, dict(b, space="values")])
    with pytest.raises(ValueError):
        g.blend([a["values"]], space="values", weights=[0])
