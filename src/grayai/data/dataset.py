"""GrayAI data dataset utilities."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Hashable, Iterable, Sequence
from pathlib import Path
from typing import Any

from torch import Tensor
from torch.utils.data import Dataset

from grayai.io import read_json, write_json


def duplicates(ids: Iterable[Hashable]) -> dict[Hashable, list[int]]:
    groups = defaultdict(list)
    for i, k in enumerate(ids):
        groups[k].append(i)
    return {k: v for k, v in groups.items() if len(v) > 1}


def inspect_dataset(rows: Sequence[dict[str, Any]], *, key: str = "id") -> dict[str, Any]:
    ids = [row[key] for row in rows]
    invalid = duplicates(ids)
    if invalid or any(x is None or x == "" for x in ids):
        raise ValueError(f"invalid or duplicate ids {invalid}")
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return {
        "count": len(rows),
        "columns": sorted({k for row in rows for k in row}),
        "fingerprint": digest,
    }


def save_manifest(path: Path | str, rows: list[dict[str, Any]]) -> None:
    write_json(path, dict(schema=1, rows=rows, **inspect_dataset(rows)))


def load_manifest(path: Path | str) -> list[dict[str, Any]]:
    obj = read_json(path)
    if obj["schema"] != 1 or inspect_dataset(obj["rows"])["fingerprint"] != obj["fingerprint"]:
        raise ValueError("manifest mismatch")
    return obj["rows"]


def tensor_stats(x: Tensor) -> dict[str, float]:
    x = x.detach().double()
    if not x.numel() or not x.isfinite().all():
        raise ValueError("expected finite samples")
    return {
        "mean": x.mean().item(),
        "std": x.std(unbiased=False).item(),
        "minimum": x.min().item(),
        "maximum": x.max().item(),
    }


class IndexedDataset(Dataset):
    """Add a stable ID to each item of a map-style dataset."""

    def __init__(self, dataset: Any, ids: Sequence[str]):
        if len(dataset) != len(ids) or duplicates(ids):
            raise ValueError("invalid IDs")
        self.ids = tuple(ids)
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[str, Any]:
        return self.ids[index], self.dataset[index]
