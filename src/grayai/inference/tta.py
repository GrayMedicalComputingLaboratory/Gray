"""GrayAI inference tta utilities."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
from torch import Tensor

from .ensemble import blend


@torch.inference_mode()
def tta(
    predict: Callable[[Tensor], Tensor],
    batch: Tensor,
    views: Iterable[tuple[Callable, Callable]],
    *,
    space: str = "logits",
) -> Tensor:
    """Include the original and restore each additional view before reduction."""
    values = [predict(batch)]
    for transform, inverse in views:
        if not callable(inverse):
            raise ValueError("missing inverse mapping")
        values.append(inverse(predict(transform(batch))))
    return blend(values, space=space)


def spatial_tta(
    predict: Callable[[Tensor], Tensor],
    batch: Tensor,
    *,
    mode: str = "2d",
    classification: bool = False,
    space: str = "logits",
) -> Tensor:
    """Average aligned predictions from an image, slice stack or volume.

    The default 2D mode operates on the last two axes. For 2.5D, supply
    [B, K, H, W] or [B, C, K, H, W]. Every slice receives the same transform,
    preserving slice order and allowing a center-slice prediction. For 3D,
    supply [B, C, D, H, W]. Extra D and H flips preserve the depth axis.
    Classification scores are averaged without spatial inversion.
    """
    mode = mode.lower()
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

    def identity(t: Tensor) -> Tensor:
        return t

    views = [(flip_width, flip_width), (turn, undo)]
    if mode == "3d":
        views.extend([(flip_height, flip_height), (flip_depth, flip_depth)])
    if classification:
        return tta(predict, batch, [(transform, identity) for transform, _ in views], space=space)

    def predict_grid(view: Tensor) -> Tensor:
        result = predict(view)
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

    return tta(predict_grid, batch, views, space=space)
