"""GrayAI data batch utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset

from grayai.utils import map_tensors


def pad_collate(items: list[Tensor]) -> tuple[Tensor, Tensor]:
    lengths = torch.tensor([len(x) for x in items])
    return torch.nn.utils.rnn.pad_sequence(items, batch_first=True), lengths


def batch_to(batch: Any, device: str, *, non_blocking: bool = False) -> Any:
    return map_tensors(batch, lambda t: t.to(device, non_blocking=non_blocking))


def make_loader(
    dataset: Dataset, *, indices: Sequence[int] | None = None, seed: int = 0, **options: Any
) -> DataLoader:
    view = Subset(dataset, indices) if indices is not None else dataset
    if "generator" not in options:
        options["generator"] = torch.Generator().manual_seed(seed)
    return DataLoader(view, **options)
