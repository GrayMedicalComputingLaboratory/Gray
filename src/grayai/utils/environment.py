"""GrayAI utils environment utilities."""

from __future__ import annotations

import logging
import platform
import time
from collections.abc import Callable
from importlib import import_module, metadata
from types import ModuleType

import torch


def optional(name: str, extra: str) -> ModuleType:
    """Load an optional provider while preserving internal import failures."""
    try:
        return import_module(name)
    except ModuleNotFoundError as e:
        if e.name != name.split(".")[0]:
            raise
        raise ModuleNotFoundError(f"Install grayai[{extra}] to use {name}", name=e.name) from e


def system_info() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "system": platform.platform(),
        "torch": metadata.version("torch"),
        "cuda": str(torch.version.cuda),
    }


def version_at_least(package: str, required: str) -> bool:
    """Compare installed distribution versions under PEP 440."""
    from packaging.version import Version

    return Version(metadata.version(package)) >= Version(required)


def format_bytes(size: int) -> str:
    if size < 0:
        raise ValueError("negative size")
    return f"{size / 2**20:.2f} MiB"


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger("grayai." + name)


class Stopwatch:
    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self.clock = clock
        self.start = clock()

    def elapsed(self) -> float:
        return self.clock() - self.start
