"""GrayAI inference tta utilities."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
from torch import Tensor

from .ensemble import blend

_Transform = Callable[[Tensor], Tensor]


@torch.inference_mode()
def tta(
    predict: Callable[[Tensor], Tensor],
    batch: Tensor,
    views: Iterable[tuple[_Transform, _Transform]] | None = None,
    *,
    mode: str | None = None,
    classification: bool = False,
    space: str = "logits",
) -> Tensor:
    """Average the original prediction with aligned test-time views.

    Without custom views, use 2D by default, 2.5D for ordered slice stacks,
    or 3D for volumes. Custom (transform, inverse) pairs replace the presets.
    Classification scores skip all inverses. Call model.eval() before inference.
    """
    if views is not None and mode is not None:
        raise ValueError("choose either mode or custom views")
    if views is None:
        mode = "2d" if mode is None else mode.lower()
        views = _spatial_views(batch, mode)

    def run(view: Tensor) -> Tensor:
        result = predict(view)
        if classification or mode is None:
            return result
        # A missing depth dimension would silently flip the channel axis instead.
        if mode == "3d" and (
            result.ndim not in (4, 5)
            or result.shape[0] != view.shape[0]
            or result.shape[-3:] != view.shape[-3:]
        ):
            raise ValueError("3D predictions must retain the input D, H, W grid")
        if result.ndim < 2:
            raise ValueError("expected spatial predictions, use classification=True for scores")
        return result

    values = [run(batch)]
    for transform, inverse in views:
        if not callable(transform) or not callable(inverse):
            raise ValueError("expected callable transform and inverse mapping")
        result = run(transform(batch))
        values.append(result if classification else inverse(result))
    return blend(values, space=space)


def _spatial_views(batch: Tensor, mode: str) -> list[tuple[_Transform, _Transform]]:
    if mode == "2d":
        if batch.ndim < 2:
            raise ValueError("2D TTA requires at least two spatial axes [..., H, W]")
    elif mode == "2.5d":
        if batch.ndim not in (4, 5):
            raise ValueError("2.5D TTA expects [B, K, H, W] or [B, C, K, H, W]")
    elif mode == "3d":
        if batch.ndim != 5:
            raise ValueError("3D TTA expects [B, C, D, H, W]")
    else:
        raise ValueError("mode must be '2d', '2.5d' or '3d'")

    def flip_width(t: Tensor) -> Tensor:
        return t.flip(-1)

    def flip_height(t: Tensor) -> Tensor:
        return t.flip(-2)

    def flip_depth(t: Tensor) -> Tensor:
        return t.flip(-3)

    def turn(t: Tensor) -> Tensor:
        return t.rot90(1, (-2, -1))

    def undo(t: Tensor) -> Tensor:
        return t.rot90(-1, (-2, -1))

    views: list[tuple[_Transform, _Transform]] = [(flip_width, flip_width), (turn, undo)]
    if mode == "3d":
        views.extend([(flip_height, flip_height), (flip_depth, flip_depth)])
    return views
