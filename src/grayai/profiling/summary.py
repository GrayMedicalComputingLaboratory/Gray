"""GrayAI profiling summary utilities."""

from __future__ import annotations

from typing import Any

import torch

from grayai.utils import optional


def model_summary(module: torch.nn.Module) -> dict[str, Any]:
    """Report total and trainable parameter counts and the shape of each named parameter.

    Args:
        module: PyTorch model to inspect for total and trainable parameter counts and shapes.

    Returns:
        A dictionary with total parameters, trainable count and shapes keyed by parameter name.
        Shared parameters are counted once.
    """
    params = dict(module.named_parameters())
    return {
        "parameters": sum(p.numel() for p in params.values()),
        "trainable": sum(p.numel() for p in params.values() if p.requires_grad),
        "shapes": {n: tuple(p.shape) for n, p in params.items()},
    }


def memory_stats(device: str = "cpu") -> dict[str, int]:
    """Read process RSS or CUDA memory counters in bytes. CPU stats require the profiling extra.

    Args:
        device: Device to query for memory usage, such as cpu or cuda:0.

    Returns:
        Byte counts for CUDA allocated, reserved and peak allocated memory, or process rss for
        non-CUDA devices.
    """
    if torch.device(device).type == "cuda":
        return {
            "allocated": torch.cuda.memory_allocated(device),
            "reserved": torch.cuda.memory_reserved(device),
            "peak": torch.cuda.max_memory_allocated(device),
        }
    return {"rss": optional("psutil", "profiling").Process().memory_info().rss}
