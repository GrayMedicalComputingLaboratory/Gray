"""GrayAI utils random utilities."""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.util import find_spec
from typing import Any

import torch
import torch.distributed as dist

from .environment import optional


def seed_everything(
    seed: int,
    *,
    numpy: bool | None = None,
    deterministic: bool | None = None,
    rank_offset: bool = False,
) -> torch.Generator:
    """Seed Python, PyTorch and optionally NumPy. Return a separate CPU generator.

    NumPy defaults to automatic detection. Pass False to keep its global state
    untouched or True to require it. Explicit deterministic settings affect the
    entire process. Strict mode can raise when an operation has no deterministic
    implementation.

    With rank_offset=True and an initialized process group, add the global
    rank modulo 2**64. Use this after model initialization and pass the original
    shared seed to DistributedSampler. This function never starts a process group.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if not -(2**63) <= seed < 2**64:
        raise ValueError("seed must be in the range [-2**63, 2**64 - 1]")
    if deterministic is not None and not isinstance(deterministic, bool):
        raise TypeError("deterministic must be a boolean or None")
    if not isinstance(rank_offset, bool):
        raise TypeError("rank_offset must be a boolean")
    if rank_offset and dist.is_available() and dist.is_initialized():
        seed = (seed + dist.get_rank()) % 2**64
    if numpy is None:
        numpy = find_spec("numpy") is not None
    elif not isinstance(numpy, bool):
        raise TypeError("numpy must be a boolean or None")
    np = optional("numpy", "numpy") if numpy else None
    generator = torch.Generator().manual_seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if np is not None:
        np.random.seed(seed % 2**32)
    if deterministic is not None:
        torch.use_deterministic_algorithms(deterministic)
        torch.backends.cudnn.deterministic = deterministic
        if deterministic:
            torch.backends.cudnn.benchmark = False
    return generator


def seed_worker(worker_id: int) -> None:
    """Use the unique PyTorch seed assigned to this DataLoader worker."""
    seed = torch.initial_seed()
    random.seed(seed)
    if find_spec("numpy") is not None:
        optional("numpy", "numpy").random.seed(seed % 2**32)


@contextmanager
def temporary_seed(seed: int) -> Iterator[torch.Generator]:
    """Restore Python and torch RNG state even if the operation fails."""
    state = random.getstate()
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        try:
            yield seed_everything(seed, numpy=False)
        finally:
            random.setstate(state)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }
    if find_spec("numpy") is not None:
        # Plain Python values keep checkpoints compatible with torch.load(weights_only=True).
        name, keys, pos, cached, value = optional("numpy", "numpy").random.get_state()
        state["numpy"] = (name, keys.tolist(), pos, cached, value)
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    if state["cuda"] and len(state["cuda"]) != torch.cuda.device_count():
        raise ValueError("CUDA device count changed")
    if "numpy" in state:
        np = optional("numpy", "numpy")
        name, keys, pos, cached, value = state["numpy"]
        np.random.set_state((name, np.asarray(keys, dtype="uint32"), pos, cached, value))
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
