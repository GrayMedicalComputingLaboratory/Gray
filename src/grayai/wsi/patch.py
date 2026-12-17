from __future__ import annotations

import math
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from .slide import _open, _pair

if TYPE_CHECKING:
    from PIL.Image import Image


def _check_overlap(overlap: float) -> None:
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")


def patch_coordinates(
    slide: Any,
    patch_size: int | tuple[int, int] = 256,
    *,
    level: int = 0,
    overlap: float = 0,
    stride: int | tuple[int, int] | None = None,
) -> Iterator[tuple[int, int]]:
    """Stream a regular grid of fully contained patches without reading their pixels.

    Args:
        slide: OpenSlide-compatible reader or a slide path.
        patch_size: Side or (width, height) at the requested level.
        level: Zero-based pyramid level.
        overlap: Fraction in [0, 1). The rounded step is at least one pixel.
        stride: Explicit step in level pixels. Requires zero overlap.

    Yields:
        Top-left (x, y) in level-zero pixels, in row-major order. Partial edges are skipped.
    """
    w, h = _pair(patch_size)
    _check_overlap(overlap)
    if stride is not None and overlap:
        raise ValueError("choose either stride or overlap")
    dx, dy = (
        _pair(stride)
        if stride is not None
        else (max(1, round(w * (1 - overlap))), max(1, round(h * (1 - overlap))))
    )
    with _open(slide) as reader:
        if not isinstance(level, int) or not 0 <= level < len(reader.level_dimensions):
            raise ValueError("invalid level")
        width, height = reader.level_dimensions[level]
        scale = reader.level_downsamples[level]
    for y in range(0, height - h + 1, dy):
        for x in range(0, width - w + 1, dx):
            yield math.floor(x * scale), math.floor(y * scale)


def extract_patches(
    slide: Any,
    patch_size: int | tuple[int, int] = 256,
    *,
    level: int = 0,
    overlap: float = 0,
    stride: int | tuple[int, int] | None = None,
) -> Iterator[tuple[tuple[int, int], Image]]:
    """Read one patch at a time using the same grid as patch_coordinates.

    Args:
        slide: OpenSlide-compatible reader or a slide path.
        patch_size: Side or (width, height) at the requested level.
        level: Zero-based pyramid level.
        overlap: Fraction in [0, 1).
        stride: Optional step in level pixels, exclusive with nonzero overlap.

    Yields:
        Each level-zero (x, y) and its RGB Pillow patch. Partial edges are skipped.
    """
    with _open(slide) as reader:
        size = _pair(patch_size)
        for xy in patch_coordinates(reader, size, level=level, overlap=overlap, stride=stride):
            yield xy, reader.read_region(xy, level, size).convert("RGB")
