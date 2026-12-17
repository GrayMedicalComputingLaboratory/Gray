from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from .patch import _check_overlap
from .slide import _open, _pair, get_thumbnail

if TYPE_CHECKING:
    from PIL.Image import Image


def generate_heatmap(
    slide: Any,
    coords: Iterable[tuple[int, int]],
    scores: Iterable[float],
    patch_size: int | tuple[int, int] = 256,
    *,
    level: int = 0,
    size: int | tuple[int, int] = 2048,
    overlap: float = 0,
    blur: bool = True,
    alpha: float = 0.5,
    cmap: str = "coolwarm",
    convert_to_percentiles: bool = False,
) -> Image:
    """Overlay CLAM-style patch scores on a bounded thumbnail.

    Args:
        slide: OpenSlide-compatible reader or a slide path.
        coords: Patch origins (x, y) in level-zero pixels.
        scores: One finite score per origin in [0, 1], or raw attention for percentiles.
        patch_size: Patch side or (width, height) at the extraction level.
        level: Pyramid level used for patch extraction.
        size: Maximum output side or (width, height) in pixels.
        overlap: Patch overlap fraction in [0, 1), used for Gaussian kernel sizing.
        blur: Smooth the score field and colour overlay using Gaussian kernels.
        alpha: Heatmap opacity from zero to one.
        cmap: Matplotlib colour map name.
        convert_to_percentiles: Convert raw scores to average ranks divided by patch count.

    Returns:
        An RGB Pillow image. Overlapping scores are averaged and uncovered pixels retain the slide.
    """
    import cv2
    import numpy as np
    from matplotlib import colormaps
    from PIL import Image

    _check_overlap(overlap)
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    wh = _pair(patch_size)
    with _open(slide) as reader:
        if not isinstance(level, int) or not 0 <= level < len(reader.level_dimensions):
            raise ValueError("invalid level")
        thumb = get_thumbnail(reader, size)
        scale = np.array(thumb.size) / reader.dimensions
        footprint = np.minimum(
            np.ceil(np.array(wh) * reader.level_downsamples[level] * scale), thumb.size
        ).astype(int)
    points = np.asarray(list(coords), dtype=float)
    values = np.asarray(list(scores), dtype=float)
    if values.ndim == 2 and values.shape[-1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or not values.size or points.shape != (values.size, 2):
        raise ValueError("expected nonempty (N, 2) coords and N scores")
    if not np.isfinite(values).all() or not np.isfinite(points).all():
        raise ValueError("coordinates and scores must be finite")
    if convert_to_percentiles:
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        values = (np.cumsum(counts) - (counts - 1) / 2)[inverse] / len(values)
    elif np.any((values < 0) | (values > 1)):
        raise ValueError("use convert_to_percentiles=True for unscaled attention scores")
    width, height = thumb.size
    if np.any(points < 0) or np.any(points * scale >= [width, height]):
        raise ValueError("patch origin outside slide")
    # Rectangle differences keep work linear in patch count plus thumbnail pixels.
    x, y = np.floor(points * scale).astype(int).T
    right = np.minimum(x + footprint[0], width)
    bottom = np.minimum(y + footprint[1], height)

    def accumulate(weights: Any, dtype: Any) -> Any:
        field = np.zeros((height + 1, width + 1), dtype=dtype)
        for row, col, sign in ((y, x, 1), (bottom, right, 1), (y, right, -1), (bottom, x, -1)):
            np.add.at(field, (row, col), sign * weights)
        for axis in (0, 1):
            np.cumsum(field, axis=axis, out=field)
        return field[:-1, :-1]

    hits = accumulate(1, np.int32)
    mask = hits > 0
    field = accumulate(values, np.float64)
    field[~mask] = 0
    field[mask] /= hits[mask]
    field = np.clip(field, 0, 1).astype(np.float32)
    kernel = tuple(2 * int(v * (1 - overlap)) + 1 for v in footprint)
    if blur:
        field = cv2.GaussianBlur(field, kernel, 0)
    colors = colormaps[cmap](field, bytes=True)[:, :, :3].copy()
    base = np.array(thumb)
    colors[~mask] = base[~mask]
    if blur:
        colors = cv2.GaussianBlur(colors, kernel, 0)
    result = cv2.addWeighted(base, 1 - alpha, colors, alpha, 0)
    result[~mask] = base[~mask]
    return Image.fromarray(result)
