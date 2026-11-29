"""Project preprocessing entrypoint. Keep image transforms here."""

from __future__ import annotations


def build_transforms(config: dict, split: str):
    """Return transforms for train, valid or test."""
