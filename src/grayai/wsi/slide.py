from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from os import PathLike
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL.Image import Image


@contextmanager
def _open(slide: Any) -> Iterator[Any]:
    if isinstance(slide, (str, PathLike)):
        from openslide import OpenSlide

        with OpenSlide(slide) as reader:
            yield reader
    else:
        yield slide


def _pair(size: int | tuple[int, int]) -> tuple[int, int]:
    values = (size, size) if isinstance(size, int) else size
    if len(values) != 2 or any(
        isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in values
    ):
        raise ValueError("size must be a positive integer or a (width, height) pair")
    return values[0], values[1]


def get_thumbnail(slide: Any, size: int | tuple[int, int] = 1024) -> Image:
    """Read an aspect-preserving thumbnail without enlarging the original.

    Args:
        slide: OpenSlide-compatible reader or a slide path.
        size: Maximum side or (width, height) in pixels.

    Returns:
        An RGB Pillow thumbnail within the requested bounds.
    """
    with _open(slide) as reader:
        return reader.get_thumbnail(_pair(size)).convert("RGB")


def get_mpp(slide: Any) -> tuple[float, float]:
    """Read physical resolution from the level-zero slide metadata.

    Args:
        slide: OpenSlide-compatible reader or a slide path.

    Returns:
        Positive (x, y) micrometres per pixel. Missing or invalid metadata raises ValueError.
    """
    with _open(slide) as reader:
        try:
            x = float(reader.properties["openslide.mpp-x"])
            y = float(reader.properties["openslide.mpp-y"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError("missing or invalid MPP metadata") from exc
    if not all(math.isfinite(v) and v > 0 for v in (x, y)):
        raise ValueError("invalid MPP metadata")
    return x, y
