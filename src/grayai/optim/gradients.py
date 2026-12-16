"""GrayAI optim gradients utilities."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor


def gradient_norms(named: Iterable[tuple[str, Tensor]]) -> dict[str, float | None]:
    """Return a norm for each named parameter, using None for missing gradients.

    Args:
        named: Name and parameter pairs such as model.named_parameters(). Gradients are read from
            .grad.

    Returns:
        A dictionary mapping parameter names to gradient L2 norms, or None for absent gradients.
    """
    return {n: None if p.grad is None else float(p.grad.detach().norm()) for n, p in named}


def clip_gradients_(params: Iterable[Tensor], max_norm: float) -> float:
    """Clip total gradient norm in place and return the original norm. Nonfinite values raise an
    error.

    Args:
        params: Parameter tensors whose gradients will be clipped in place. Supply each once.
        max_norm: Positive upper limit on the combined L2 norm of all gradients.

    Returns:
        The total L2 norm before clipping as a float, after any unscaling. Gradients are modified
        in place.
    """
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    return float(torch.nn.utils.clip_grad_norm_(list(params), max_norm, error_if_nonfinite=True))


def clip_grad_norm(params: Iterable[Tensor], max_norm: float, *, scale: float = 1.0) -> float:
    """Unscale gradients once before clipping, returning the original unscaled norm.

    Args:
        params: Parameter tensors whose gradients will be clipped in place. Supply each once.
        max_norm: Positive upper limit on the combined L2 norm of all gradients.
        scale: Positive scale factor to divide gradients by before clipping.

    Returns:
        The total L2 norm before clipping as a float, after any unscaling. Gradients are modified
        in place.
    """
    import math

    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("invalid scale or maximum norm")
    tensors = list(params)
    if len(set(map(id, tensors))) != len(tensors):
        raise ValueError("duplicate parameters")
    if scale != 1:
        for t in tensors:
            if t.grad is not None:
                t.grad.div_(scale)
    return clip_gradients_(tensors, max_norm)


def accumulation_step(index: int, total: int, factor: int) -> tuple[float, bool]:
    """Return loss multiplier and end of window for equal-size microbatches.

    Args:
        index: Current batch index from zero to total − 1.
        total: Total batches in this epoch, used to adjust the final partial window.
        factor: Positive number of batches to accumulate per optimizer update.

    Returns:
        A pair (loss_multiplier, should_step). The multiplier is the reciprocal of the actual
        window length. The flag is True on the final microbatch of that window.
    """
    if not 0 <= index < total or factor < 1:
        raise ValueError("invalid window")
    width = min(factor, total - index // factor * factor)
    return 1 / width, (index + 1) % factor == 0 or index == total - 1
