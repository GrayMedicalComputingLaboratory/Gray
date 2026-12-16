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
    classification: bool = False,
    space: str = "logits",
) -> Tensor:
    """Apply horizontal flip and quarter turn with inverse spatial alignment."""

    def flip(t: Tensor) -> Tensor:
        return t.flip(-1)

    def turn(t: Tensor) -> Tensor:
        return t.rot90(1, (-2, -1))

    def undo(t: Tensor) -> Tensor:
        return t.rot90(-1, (-2, -1))

    def identity(t: Tensor) -> Tensor:
        return t

    return tta(
        predict,
        batch,
        [
            (flip, identity if classification else flip),
            (turn, identity if classification else undo),
        ],
        space=space,
    )
