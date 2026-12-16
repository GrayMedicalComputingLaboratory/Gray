"""GrayAI inference predict utilities."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import nullcontext

import torch
from torch import Tensor


def predict_batch(
    predict: Callable[[Tensor], Tensor], batch: Tensor, *, amp_dtype: torch.dtype | None = None
) -> Tensor:
    return next(predict_batches(predict, [batch], amp_dtype=amp_dtype))


def predict_batches(
    predict: Callable[[Tensor], Tensor],
    batches: Iterable[Tensor],
    *,
    amp_dtype: torch.dtype | None = None,
) -> Iterator[Tensor]:
    for batch in batches:
        ctx = (
            torch.autocast(batch.device.type, dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )
        with torch.inference_mode(), ctx:
            output = predict(batch)
        if len(output) != len(batch):
            raise ValueError("changed batch dimension")
        yield output
