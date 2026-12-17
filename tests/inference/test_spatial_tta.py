import pytest
import torch

from grayai.inference import TTA


def test_default_preserves_2d_views():
    x = torch.arange(48.0).reshape(2, 2, 3, 4)
    seen = []

    def predict(view):
        seen.append(view)
        return view[:, :1] + 1

    result = TTA(predict, x)
    torch.testing.assert_close(seen, [x, x.flip(-1), x.rot90(1, (-2, -1))])
    torch.testing.assert_close(result, x[:, :1] + 1)
    torch.testing.assert_close(result, TTA(predict, x, mode="2D"))


@pytest.mark.parametrize("as_channels", [True, False])
def test_slice_stack_keeps_slice_order_and_center_alignment(as_channels):
    volume = torch.arange(120.0).reshape(2, 1, 3, 4, 5)
    batch = volume[:, 0] if as_channels else volume
    seen = []

    def predict(view):
        seen.append(view)
        stack = view.unsqueeze(1) if as_channels else view
        return stack[:, :, 1] + stack[:, :, 2] - stack[:, :, 0]

    result = TTA(predict, batch, mode="2.5D")
    torch.testing.assert_close(seen, [batch, batch.flip(-1), batch.rot90(1, (-2, -1))])
    torch.testing.assert_close(result, volume[:, :, 1] + 40)


@pytest.mark.parametrize("with_channels", [True, False])
def test_volume_alignment_and_views(with_channels):
    x = torch.arange(240.0, dtype=torch.float64).reshape(2, 2, 3, 4, 5)
    seen = []

    def predict(view):
        assert torch.is_inference_mode_enabled()
        seen.append(view)
        return view[:, :1] if with_channels else view[:, 0]

    out = TTA(predict, x, mode="3d")
    torch.testing.assert_close(seen, [x, x.flip(-1), x.rot90(1, (-2, -1)), x.flip(-2), x.flip(-3)])
    torch.testing.assert_close(out, x[:, :1] if with_channels else x[:, 0])


@pytest.mark.parametrize("mode", ["2d", "2.5d", "3D"])
def test_classification_averages_scores_without_inversion(mode):
    x = torch.linspace(0, 1, 240).reshape(2, 2, 3, 4, 5)
    if mode != "3D":
        x = x[:, :, 0]
    views = [x, x.flip(-1), x.rot90(1, (-2, -1))]
    if mode == "3D":
        views.extend([x.flip(-2), x.flip(-3)])

    def classify(view):
        return view.flatten(2)[:, :, 0]

    expected = torch.stack([classify(view) for view in views]).mean(0)
    out = TTA(classify, x, mode=mode, classification=True, space="probabilities")
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize(
    "mode,shape", [("2d", (3,)), ("2.5d", (2, 3, 4)), ("3d", (1, 2, 3, 4)), ("4d", (1, 2))]
)
def test_invalid_inputs_before_prediction(mode, shape):
    with pytest.raises(ValueError):
        TTA(lambda _: pytest.fail("unexpected prediction"), torch.zeros(shape), mode=mode)


def test_missing_depth_and_invalid_probabilities():
    x = torch.ones(2, 1, 3, 4, 5)
    with pytest.raises(ValueError, match="D, H, W"):
        TTA(lambda view: view[:, :, 1], x, mode="3d")
    with pytest.raises(ValueError, match="probabilities"):
        TTA(lambda view: view * 2, x, mode="3d", space="probabilities")


def test_custom_views_replace_presets_and_include_original():
    seen = []
    x = torch.arange(6.0).reshape(2, 3)

    def predict(view):
        seen.append(view)
        return view.square()

    def flip(t):
        return t.flip(-2)

    result = TTA(predict, x, iter([(flip, flip)]), space="values")
    torch.testing.assert_close(seen, [x, flip(x)])
    torch.testing.assert_close(result, x.square())
    torch.testing.assert_close(TTA(predict, x, []), x.square())
    assert len(seen) == 3


def test_custom_classification_skips_inverse_and_preserves_vector_inputs():
    x = torch.tensor([1.0, 3.0])
    views = [(lambda t: t * 2, lambda _: pytest.fail("unexpected inversion"))]
    torch.testing.assert_close(TTA(lambda t: t, x, views=views, classification=True), 1.5 * x)
    with pytest.raises(ValueError, match="either mode or custom views"):
        TTA(lambda _: pytest.fail("unexpected prediction"), x, views, mode="3d")
