"""GrayAI inference predict utilities."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import nullcontext

import torch
from torch import Tensor


def predict_batch(
    predict: Callable[[Tensor], Tensor], batch: Tensor, *, amp_dtype: torch.dtype | None = None
) -> Tensor:
    """Run one batch in inference mode with optional mixed precision. Output batch size must be
    preserved.

    Args:
        predict: Function mapping a batch to predictions with the same leading dimension.
        batch: Single input batch with samples along the first axis.
        amp_dtype: Autocast dtype, such as torch.float16. None leaves autocast disabled.

    Returns:
        The predictor's tensor with the same leading batch size as the input. Remaining
        dimensions depend on the predictor.
    """
    return next(predict_batches(predict, [batch], amp_dtype=amp_dtype))


def predict_batches(
    predict: Callable[[Tensor], Tensor],
    batches: Iterable[Tensor],
    *,
    amp_dtype: torch.dtype | None = None,
) -> Iterator[Tensor]:
    """Yield predictions one batch at a time. The caller sets external models to evaluation mode.

    Args:
        predict: Function mapping a batch to predictions with the same leading dimension.
        batches: Iterable of input tensors processed one batch at a time in order.
        amp_dtype: Autocast dtype, such as torch.float16. None leaves autocast disabled.

    Yields:
        One prediction tensor per input batch, in order, preserving each batch's leading
        dimension.
    """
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
