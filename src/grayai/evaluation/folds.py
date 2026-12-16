"""GrayAI evaluation folds utilities."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from grayai.data import split_indices


def cross_validation(n: int, folds: int, **kwargs: Any) -> list[tuple[list[int], list[int]]]:
    return [
        (sorted(set(range(n)) - set(valid)), valid) for valid in split_indices(n, folds, **kwargs)
    ]


def assemble_oof(
    expected: Mapping[str, int], rows: Iterable[tuple[str, int, Any]]
) -> dict[str, Any]:
    """Accept one held-out result per sample per call (one repeat)."""
    result = {}
    for key, fold, value in rows:
        if key in result or key not in expected or fold != expected[key]:
            raise ValueError(f"unexpected, repeated or wrong fold: {key}")
        result[key] = value
    if result.keys() != expected.keys():
        raise ValueError("missing predictions")
    return {key: result[key] for key in expected}


class OOFCollector:
    """Collect a single repeat of out-of-fold predictions keyed by sample ID."""

    def __init__(self, expected: Mapping[str, int]):
        self.expected = dict(expected)
        self.records: dict[str, Any] = {}

    def add(self, fold: int, ids: Sequence[str], values: Sequence[Any]) -> None:
        if (
            len(ids) != len(values)
            or len(set(ids)) != len(ids)
            or any(
                k in self.records or k not in self.expected or self.expected[k] != fold for k in ids
            )
        ):
            raise ValueError("invalid OOF batch")
        self.records.update(zip(ids, values, strict=True))

    def finalize(self) -> dict[str, Any]:
        return assemble_oof(
            self.expected, ((k, self.expected[k], v) for k, v in self.records.items())
        )
