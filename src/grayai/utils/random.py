"""GrayAI utils random utilities."""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

from .environment import optional


def seed_everything(seed: int, *, numpy: bool = False) -> torch.Generator:
    random.seed(seed)
    torch.manual_seed(seed)
    if numpy:
        optional("numpy", "numpy").random.seed(seed % 2**32)
    return torch.Generator().manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    random.seed(torch.initial_seed())


@contextmanager
def temporary_seed(seed: int) -> Iterator[torch.Generator]:
    """Restore Python and torch RNG state even if the operation fails."""
    state = random.getstate()
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        try:
            yield seed_everything(seed)
        finally:
            random.setstate(state)


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    if state["cuda"] and len(state["cuda"]) != torch.cuda.device_count():
        raise ValueError("CUDA device count changed")
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
