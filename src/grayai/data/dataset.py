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
    """Map each repeated ID to all its positions.

    Args:
        ids: Hashable identifiers in original order for locating duplicate positions.

    Returns:
        A dictionary mapping repeated IDs to all their zero-based positions, empty if IDs are
        unique.
    """
    groups = defaultdict(list)
    for i, k in enumerate(ids):
        groups[k].append(i)
    return {k: v for k, v in groups.items() if len(v) > 1}


def inspect_dataset(rows: Sequence[dict[str, Any]], *, key: str = "id") -> dict[str, Any]:
    """Validate unique IDs and return row count, column names and a SHA-256 content fingerprint.

    Args:
        rows: JSON-serializable sample records, each with a unique, nonempty ID.
        key: Field in each row to check for unique identifiers.

    Returns:
        A dictionary containing count, sorted columns and the SHA-256 fingerprint.
    """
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
    """Atomically write dataset rows, schema version and fingerprint to JSON.

    Args:
        path: Destination JSON file for records and their fingerprint.
        rows: One JSON record per sample with a unique, nonempty id field.

    Returns:
        None. Writes rows and validation metadata to the manifest file.
    """
    write_json(path, dict(schema=1, rows=rows, **inspect_dataset(rows)))


def load_manifest(path: Path | str) -> list[dict[str, Any]]:
    """Read manifest rows after validating the schema and content fingerprint.

    Args:
        path: JSON manifest to read and verify against its stored fingerprint.

    Returns:
        The verified list of row dictionaries in saved order.
    """
    obj = read_json(path)
    if obj["schema"] != 1 or inspect_dataset(obj["rows"])["fingerprint"] != obj["fingerprint"]:
        raise ValueError("manifest mismatch")
    return obj["rows"]


def tensor_stats(x: Tensor) -> dict[str, float]:
    """Return the mean, population standard deviation and extrema of a nonempty finite tensor.

    Args:
        x: Nonempty tensor of finite observations to summarize.

    Returns:
        Four floats under mean, std (population), minimum and maximum across all elements.
    """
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
    """Add a stable ID to each item of a map-style dataset.

    Args:
        dataset: Underlying dataset supporting positional indexing and len().
        ids: Unique identifiers in dataset order, one per sample.
    """

    def __init__(self, dataset: Any, ids: Sequence[str]):
        if len(dataset) != len(ids) or duplicates(ids):
            raise ValueError("invalid IDs")
        self.ids = tuple(ids)
        self.dataset = dataset

    def __len__(self) -> int:
        """Count indexed samples.

        Returns:
            The number of sample IDs.
        """
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[str, Any]:
        """Read one sample and its ID.

        Args:
            index: Position used to look up both the sample and its ID.

        Returns:
            The pair (sample_id, original_sample) at the requested position.
        """
        return self.ids[index], self.dataset[index]
