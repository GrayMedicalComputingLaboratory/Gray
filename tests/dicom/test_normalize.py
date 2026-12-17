import numpy as np
import pytest

from grayai.dicom import normalize_intensity


def test_normalization():
    image = np.arange(5, dtype=np.int16).reshape(1, 1, 5)
    result = normalize_intensity(image)
    assert result.dtype == np.float32 and result.shape == image.shape
    assert result.mean() == pytest.approx(0, abs=1e-6)
    assert result.std() == pytest.approx(1)
    np.testing.assert_allclose(normalize_intensity(image, "minmax"), image / 4)
    np.testing.assert_allclose(
        normalize_intensity(image, "percentile", percentiles=(25, 75)).ravel(), [0, 0, 0.5, 1, 1]
    )
    np.testing.assert_array_equal(image.ravel(), np.arange(5))


@pytest.mark.parametrize("method", ["zscore", "minmax", "percentile"])
def test_constant(method):
    assert not normalize_intensity(np.ones((3, 4)), method).any()


def test_invalid():
    for image in ([], [np.nan], [np.inf], ["text"]):
        with pytest.raises(ValueError):
            normalize_intensity(image)
    with pytest.raises(ValueError):
        normalize_intensity([1, 2], "percentile", percentiles=(80, 20))
    with pytest.raises(ValueError):
        normalize_intensity([1, 2], "invalid")
