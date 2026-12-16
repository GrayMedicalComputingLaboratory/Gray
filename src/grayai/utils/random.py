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
    """Seed Python, PyTorch and optionally NumPy for reproducible training.

    For rank-specific randomness, call after model initialization. This function never starts a
    process group.

    Args:
        seed: Integer from −2⁶³ to 2⁶⁴−1 used for Python, PyTorch and the returned generator.
        numpy: None detects NumPy, True requires it and False leaves its state untouched. Only
            global np.random is seeded, using the seed modulo 2³².
        deterministic: None preserves existing settings. True requires deterministic algorithms
            process-wide and disables cuDNN benchmarking. Unsupported operations may raise. False
            clears the requirement without changing benchmarking.
        rank_offset: Defaults to False. When True with an initialized PyTorch process group, use
            (seed + global rank) modulo 2⁶⁴. Otherwise keep the original seed. Give
            DistributedSampler the shared base seed.

    Returns:
        An independent CPU torch.Generator seeded with the effective seed, suitable for
        DataLoader(generator=...). The call also seeds process-wide generators.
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
    """Use the unique PyTorch seed assigned to this DataLoader worker.

    Args:
        worker_id: Worker index supplied by DataLoader. The seed itself comes from
            torch.initial_seed().

    Returns:
        None. Seeds the worker's Python and optional NumPy generators from torch.initial_seed().
    """
    seed = torch.initial_seed()
    random.seed(seed)
    if find_spec("numpy") is not None:
        optional("numpy", "numpy").random.seed(seed % 2**32)


@contextmanager
def temporary_seed(seed: int) -> Iterator[torch.Generator]:
    """Restore Python and torch RNG state even if the operation fails.

    Args:
        seed: Temporary seed for Python and PyTorch inside the context.

    Yields:
        An independent CPU generator for the context. Python and PyTorch CPU and CUDA random
        states are restored on exit, including on exceptions. NumPy is untouched.
    """
    state = random.getstate()
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        try:
            yield seed_everything(seed, numpy=False)
        finally:
            random.setstate(state)


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, global NumPy when installed, PyTorch CPU and initialized CUDA random states.

    Returns:
        A checkpoint mapping containing python, cpu, cuda (an empty list before initialization)
        and numpy when installed.
    """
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
    """Restore captured generator states. CUDA states require the original device count.

    Args:
        state: Snapshot from capture_rng_state(). Restoring CUDA state requires the same device
            count.

    Returns:
        None. Replaces process-wide random states with the captured states.
    """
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
