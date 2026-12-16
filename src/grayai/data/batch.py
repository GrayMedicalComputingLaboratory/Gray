"""GrayAI data batch utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset

from grayai.utils import map_tensors


def pad_collate(items: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Zero-pad variable-length tensors and return a batch-first tensor and original lengths.

    Args:
        items: Tensors of varying lengths on the first axis with matching trailing dimensions.
            Shorter sequences are padded with zeros.

    Returns:
        A pair (padded, lengths). Inputs [L_i, ...] become [B, max(L_i), ...] with trailing zeros
        and an int64 vector [B] of original lengths.
    """
    lengths = torch.tensor([len(x) for x in items])
    return torch.nn.utils.rnn.pad_sequence(items, batch_first=True), lengths


def batch_to(batch: Any, device: str, *, non_blocking: bool = False) -> Any:
    """Move tensors in nested batches to the target device while preserving other fields.

    Args:
        batch: Batch containing the tensors to move, including nested tensors.
        device: Destination device for tensors, such as cpu or cuda:0.
        non_blocking: Request asynchronous copies where supported by the device.

    Returns:
        The nested batch with tensors on the target device and other fields unchanged.
    """
    return map_tensors(batch, lambda t: t.to(device, non_blocking=non_blocking))


def make_loader(
    dataset: Dataset, *, indices: Sequence[int] | None = None, seed: int = 0, **options: Any
) -> DataLoader:
    """Create a seeded data loader and optionally select a subset by index.

    Args:
        dataset: PyTorch dataset supplying the samples.
        indices: Subset positions to load. Omit to use the whole dataset.
        seed: Seed for a new DataLoader generator. An explicit generator takes precedence.
        **options: DataLoader options such as batch_size, shuffle and num_workers.

    Returns:
        A DataLoader over the dataset or selected subset. An explicit generator takes precedence
        over seed.
    """
    view = Subset(dataset, indices) if indices is not None else dataset
    if "generator" not in options:
        options["generator"] = torch.Generator().manual_seed(seed)
    return DataLoader(view, **options)
