"""GrayAI profiling summary utilities."""

from __future__ import annotations

from typing import Any

import torch

from grayai.utils import optional


def model_summary(module: torch.nn.Module) -> dict[str, Any]:
    params = dict(module.named_parameters())
    return {
        "parameters": sum(p.numel() for p in params.values()),
        "trainable": sum(p.numel() for p in params.values() if p.requires_grad),
        "shapes": {n: tuple(p.shape) for n, p in params.items()},
    }


def memory_stats(device: str = "cpu") -> dict[str, int]:
    if torch.device(device).type == "cuda":
        return {
            "allocated": torch.cuda.memory_allocated(device),
            "reserved": torch.cuda.memory_reserved(device),
            "peak": torch.cuda.max_memory_allocated(device),
        }
    return {"rss": optional("psutil", "profiling").Process().memory_info().rss}
