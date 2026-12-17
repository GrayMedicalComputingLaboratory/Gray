from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike
    from pydicom.dataset import Dataset


def apply_window(image: ArrayLike, center: float, width: float) -> np.ndarray:
    """Apply one DICOM LINEAR window to modality values before display inversion.

    Args:
        image: Numeric array in modality units, such as HU for CT.
        center: Finite window center in the same units.
        width: Finite window width of at least one. One gives a binary threshold.

    Returns:
        A uint8 array of the same shape, clipped to [0, 255].
    """
    import numpy as np

    if not math.isfinite(center) or not math.isfinite(width) or width < 1:
        raise ValueError("expected finite center and width >= 1")
    pixels = np.asarray(image, dtype=np.float64)
    if not np.isfinite(pixels).all():
        raise ValueError("image must be finite")
    if width == 1:
        return (pixels > center - 0.5).astype(np.uint8) * 255
    scaled = (pixels - (center - 0.5)) / (width - 1) + 0.5
    return np.rint(np.clip(scaled, 0, 1) * 255).astype(np.uint8)


def to_hu(dataset: Dataset) -> np.ndarray:
    """Convert stored CT pixels using a single linear calibration.

    Args:
        dataset: Conventional pydicom CT dataset with RescaleSlope and RescaleIntercept.
            If present, RescaleType must be HU. Per-frame calibrations are unsupported.

    Returns:
        Float32 Hounsfield units in the original pixel array shape, without windowing.
    """
    import numpy as np

    if dataset.get("Modality") != "CT" or dataset.get("RescaleType", "HU") != "HU":
        raise ValueError("expected CT data in HU")
    if any(
        key in dataset
        for key in (
            "ModalityLUTSequence",
            "PerFrameFunctionalGroupsSequence",
            "SharedFunctionalGroupsSequence",
        )
    ):
        raise ValueError("only a single linear CT calibration is supported")
    if "RescaleSlope" not in dataset or "RescaleIntercept" not in dataset:
        raise ValueError("missing RescaleSlope or RescaleIntercept")
    slope, intercept = float(dataset.RescaleSlope), float(dataset.RescaleIntercept)
    if not math.isfinite(slope) or not slope or not math.isfinite(intercept):
        raise ValueError("invalid CT calibration")
    return dataset.pixel_array.astype(np.float32) * slope + intercept


def convert_monochrome(image: np.ndarray, photometric: str) -> np.ndarray:
    """Standardize windowed grayscale images to black at zero.

    Args:
        image: Windowed uint8 pixels, such as the output of apply_window.
        photometric: DICOM PhotometricInterpretation, MONOCHROME1 or MONOCHROME2.

    Returns:
        A new uint8 array with MONOCHROME1 inverted and MONOCHROME2 unchanged.
    """
    import numpy as np

    if image.dtype != np.uint8:
        raise TypeError("expected windowed uint8 pixels")
    if photometric == "MONOCHROME1":
        return 255 - image
    if photometric == "MONOCHROME2":
        return image.copy()
    raise ValueError("expected MONOCHROME1 or MONOCHROME2")
