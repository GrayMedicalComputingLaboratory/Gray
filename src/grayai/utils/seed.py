"""Reproducible training and DataLoader worker seeds."""

from __future__ import annotations

import random
from importlib import import_module
from importlib.util import find_spec
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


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
    import torch

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if not -(2**63) <= seed < 2**64:
        raise ValueError("seed must be in the range [-2**63, 2**64 - 1]")
    if deterministic is not None and not isinstance(deterministic, bool):
        raise TypeError("deterministic must be a boolean or None")
    if not isinstance(rank_offset, bool):
        raise TypeError("rank_offset must be a boolean")
    if rank_offset:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            seed = (seed + dist.get_rank()) % 2**64
    if numpy is None:
        numpy = find_spec("numpy") is not None
    elif not isinstance(numpy, bool):
        raise TypeError("numpy must be a boolean or None")
    np = import_module("numpy") if numpy else None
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
    import torch

    seed = torch.initial_seed()
    random.seed(seed)
    if find_spec("numpy") is not None:
        import_module("numpy").random.seed(seed % 2**32)
