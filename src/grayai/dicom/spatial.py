from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import SimpleITK as sitk
    from pydicom.dataset import Dataset


def _spacing(values: Sequence[float]) -> tuple[float, ...]:
    result = tuple(float(v) for v in values)
    if len(result) not in (2, 3) or not all(math.isfinite(v) and v > 0 for v in result):
        raise ValueError("expected two or three positive finite spacings")
    return result


def get_spacing(image: Dataset | sitk.Image) -> tuple[float, ...]:
    """Get physical sampling intervals in SimpleITK axis order.

    Args:
        image: A 2D or 3D SimpleITK image or a pydicom dataset with PixelSpacing.
            For a dataset, only SpacingBetweenSlices supplies the third interval.

    Returns:
        (x, y) or (x, y, z) millimetres. SliceThickness is never used as spacing.
    """
    from pydicom.dataset import Dataset

    if not isinstance(image, Dataset):
        return _spacing(image.GetSpacing())
    pixels = image.get("PixelSpacing")
    if pixels is None or len(pixels) != 2:
        raise ValueError("missing or invalid PixelSpacing")
    z = image.get("SpacingBetweenSlices")
    xy = (pixels[1], pixels[0])
    return _spacing(xy if z is None else (*xy, abs(float(z))))


def resample(image: sitk.Image, spacing: Sequence[float], *, is_mask: bool = False) -> sitk.Image:
    """Resample a scalar image on a grid aligned to its original physical axes.

    Args:
        image: Scalar 2D or 3D SimpleITK image.
        spacing: Positive target spacing in millimetres, ordered (x, y[, z]).
        is_mask: Use nearest neighbours and preserve label type for masks.

    Returns:
        A SimpleITK image with the original origin and direction. Intensity images use
        linear interpolation and float32 output. Grid size rounds the center-to-center extent.
    """
    import SimpleITK as sitk

    target = _spacing(spacing)
    if len(target) != image.GetDimension() or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("expected a scalar image matching spacing dimensions")
    size = [
        1 + round((n - 1) * old / new)
        for n, old, new in zip(image.GetSize(), image.GetSpacing(), target, strict=True)
    ]
    return sitk.Resample(
        image,
        size,
        sitk.Transform(),
        sitk.sitkNearestNeighbor if is_mask else sitk.sitkLinear,
        image.GetOrigin(),
        target,
        image.GetDirection(),
        0.0,
        image.GetPixelID() if is_mask else sitk.sitkFloat32,
        True,
    )


def extract_slices(
    volume: np.ndarray, axis: int = 0, indices: Sequence[int] | None = None
) -> np.ndarray:
    """Select slices in array order without anatomical reorientation.

    Args:
        volume: Three-dimensional NumPy array in (z, y, x) order.
        axis: Slice axis, 0 for z, 1 for y or 2 for x.
        indices: Zero-based slice indices, in the desired order. None selects all slices.

    Returns:
        An array with slices on the first axis and the other axes in their original order.
        Selecting all slices returns a view.
    """
    import numpy as np

    if volume.ndim != 3 or axis not in (0, 1, 2):
        raise ValueError("expected a 3D volume and axis in (0, 1, 2)")
    stack = np.moveaxis(volume, axis, 0)
    if indices is None:
        return stack
    if any(not isinstance(i, (int, np.integer)) or not 0 <= i < len(stack) for i in indices):
        raise ValueError("invalid slice index")
    return stack[np.asarray(indices, dtype=np.intp)]
