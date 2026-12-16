import pytest
import torch

import grayai.visualization as v


def test_cam():
    x = torch.ones(1, 2, 3, 4)
    assert torch.equal(v.grad_cam(x, x), torch.full((1, 3, 4), 2.0))
    with pytest.raises(ValueError):
        v.grad_cam(x, x[0])


def test_plots():
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    x = torch.eye(3)
    plots = [
        v.confusion_matrix(x, ["a", "b", "c"]),
        v.training_curves({"train": [1.0, 2.0]}),
        v.overlay(x, mask=x, boxes=torch.tensor([[0, 0, 1, 1]])),
        v.ErrorGallery({"x": x}, {"x": "test"}).render(["x"]),
    ]
    assert len(plots[2].axes[0].patches) == 1
    assert plots[3].axes[0].get_title() == "test"
    for fig in plots:
        fig.canvas.draw()
        plt.close(fig)
