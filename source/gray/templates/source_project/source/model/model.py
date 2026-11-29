"""Project model entrypoint. Add classification, segmentation or detection models here."""

from __future__ import annotations


def build_model(config: dict):
    """Build and return the model for the configured task."""
