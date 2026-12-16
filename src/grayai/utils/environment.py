"""GrayAI utils environment utilities."""

from __future__ import annotations

import logging
import os
import platform
import time
from collections.abc import Callable
from importlib import import_module, metadata
from types import ModuleType

import torch

from .device import resolve_device


def optional(name: str, extra: str) -> ModuleType:
    """Load an optional provider while preserving internal import failures."""
    try:
        return import_module(name)
    except ModuleNotFoundError as e:
        if e.name != name.split(".")[0]:
            raise
        raise ModuleNotFoundError(f"Install grayai[{extra}] to use {name}", name=e.name) from e


def system_info(*, detailed: bool = False) -> dict[str, str]:
    """Return software versions and optionally probe hardware for experiment logs."""
    info = {
        "python": platform.python_version(),
        "system": platform.platform(),
        "torch": metadata.version("torch"),
        "cuda": str(torch.version.cuda),
    }
    if detailed:
        kind = resolve_device().type
        info.update(
            machine=platform.machine(),
            cpu_count=str(os.cpu_count()),
            device=kind,
            cuda_available=str(torch.cuda.is_available()),
            cudnn=str(torch.backends.cudnn.version()) if kind == "cuda" else "None",
        )
        if kind in {"cuda", "xpu"}:
            backend = getattr(torch, kind)
            for index in range(backend.device_count()):
                props = backend.get_device_properties(index)
                info[f"{kind}:{index}"] = f"{props.name} ({props.total_memory / 2**30:.2f} GiB)"
    return info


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
