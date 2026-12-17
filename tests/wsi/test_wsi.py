from types import SimpleNamespace

import numpy as np
import openslide
import pytest
from matplotlib import colormaps
from PIL import Image

from grayai.wsi import extract_patches, generate_heatmap, get_mpp, get_thumbnail, patch_coordinates


@pytest.fixture
def slide():
    with openslide.ImageSlide(Image.new("RGB", (48, 24), "white")) as reader:
        yield reader


def test_slide(slide, monkeypatch, tmp_path):
    assert get_thumbnail(slide, 24).size == (24, 12)
    assert get_thumbnail(slide, 100).size == (48, 24)
    with pytest.raises(ValueError):
        get_mpp(slide)
    reader = SimpleNamespace(properties={"openslide.mpp-x": "0.25", "openslide.mpp-y": "0.5"})
    assert get_mpp(reader) == (0.25, 0.5)
    reader.properties["openslide.mpp-x"] = "nan"
    with pytest.raises(ValueError):
        get_mpp(reader)
    monkeypatch.setattr(
        openslide, "OpenSlide", lambda path: openslide.ImageSlide(Image.new("RGB", (8, 8)))
    )
    assert get_thumbnail(tmp_path / "sample.svs").size == (8, 8)


def test_grid(slide):
    assert list(patch_coordinates(slide, (16, 24))) == [(0, 0), (16, 0), (32, 0)]
    coords = list(patch_coordinates(slide, 16, overlap=0.5))
    assert len(coords) == 10 and coords[-1] == (32, 8)
    gen = extract_patches(slide, 16, stride=8)
    patches = list(gen)
    assert [xy for xy, _ in patches] == coords
    assert all(im.size == (16, 16) and im.mode == "RGB" for _, im in patches)
    assert not list(patch_coordinates(slide, 64))
    for options in [
        dict(overlap=1),
        dict(overlap=0.5, stride=2),
        dict(level=-1),
        dict(patch_size=0),
    ]:
        with pytest.raises(ValueError):
            list(patch_coordinates(slide, **options))


def test_scaled_coordinates(slide):
    reader = SimpleNamespace(
        dimensions=(48, 24),
        level_dimensions=((48, 24), (19, 9)),
        level_downsamples=(1, 2.5),
        get_thumbnail=slide.get_thumbnail,
    )
    xy = list(patch_coordinates(reader, 3, level=1))
    assert xy[1] == (7, 0) and xy[-1] == (37, 15)
    out = generate_heatmap(reader, [xy[1]], [1], 3, level=1, size=24, blur=False)
    assert out.size == (24, 12)
    assert np.count_nonzero(np.array(out)[:, :, 0] != 255) == 16


def test_overlap_blur_and_background(slide):
    coords = [(0, 0), (8, 0)]
    args = (slide, coords, [0, 1], 16)
    raw = np.array(generate_heatmap(*args, alpha=1, blur=False))
    expected = colormaps["coolwarm"]([0.0, 0.5, 1.0], bytes=True)[:, :3]
    np.testing.assert_array_equal(raw[0, [0, 8, 16]], expected)
    smooth = np.array(generate_heatmap(*args, overlap=0.5, alpha=1))
    assert np.all(smooth[:, 24:] == 255) and np.all(smooth[16:] == 255)
    assert len(np.unique(smooth[0, :24], axis=0)) > 3
    assert not np.array_equal(smooth, generate_heatmap(*args, alpha=1, overlap=0.25))
    assert np.all(np.array(generate_heatmap(*args, alpha=0)) == 255)
    assert generate_heatmap(slide, [(47, 23)], [1], 1000000).size == (48, 24)


def test_rank_and_clip(slide):
    out = generate_heatmap(
        slide,
        [(0, 0), (8, 0), (47, 23)],
        np.array([[-5], [-5], [8]]),
        8,
        alpha=1,
        convert_to_percentiles=True,
        blur=False,
        cmap="gray",
    )
    assert out.getpixel((0, 0)) == out.getpixel((8, 0)) == (128, 128, 128)
    assert out.getpixel((47, 23)) == (255, 255, 255)


@pytest.mark.parametrize(
    "coords,scores,opts",
    [
        ([], [], {}),
        ([(0, 0)], [1, 2], {}),
        ([(0, 0)], [np.inf], {}),
        ([(0, 0)], [-1], {}),
        ([(48, 0)], [1], {}),
        ([(0, 0)], [1], dict(alpha=2)),
        ([(0, 0)], [1], dict(level=1)),
    ],
)
def test_invalid(slide, coords, scores, opts):
    with pytest.raises(ValueError):
        generate_heatmap(slide, coords, scores, **opts)
