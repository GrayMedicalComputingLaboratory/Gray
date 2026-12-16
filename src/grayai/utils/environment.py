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
    """Load an optional provider while preserving internal import failures.

    Args:
        name: Python module path to import, for example PIL.Image.
        extra: GrayAI extra to suggest when the module is missing, such as vision.

    Returns:
        The imported Python module. A missing provider raises ModuleNotFoundError with the extra
        to install.
    """
    try:
        return import_module(name)
    except ModuleNotFoundError as e:
        if e.name != name.split(".")[0]:
            raise
        raise ModuleNotFoundError(f"Install grayai[{extra}] to use {name}", name=e.name) from e


def system_info(*, detailed: bool = False) -> dict[str, str]:
    """Collect software versions and optional hardware details for experiment logs.

    Args:
        detailed: Off by default. Probe CPU information, automatic device selection, CUDA
            availability, cuDNN version and the names and total memory of visible devices on the
            selected CUDA or XPU backend.

    Returns:
        A dictionary of strings with python, system, torch and cuda (build version). Detailed
        mode adds machine, cpu_count, device, cuda_available, cudnn and an entry such as cuda:0
        for each visible CUDA or XPU device on the selected backend.
    """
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
    """Compare installed distribution versions under PEP 440.

    Args:
        package: Installed distribution name used to look up version metadata.
        required: Minimum acceptable version string, such as 2.1.0, inclusive.

    Returns:
        True if the installed version is at least required. A missing distribution raises
        PackageNotFoundError.
    """
    from packaging.version import Version

    return Version(metadata.version(package)) >= Version(required)


def format_bytes(size: int) -> str:
    """Format a nonnegative byte count in MiB to two decimal places.

    Args:
        size: Nonnegative byte count, converted using 2²⁰ bytes per MiB.

    Returns:
        A string in MiB with two decimal places, e.g. '1.00 MiB' for 1048576 bytes.
    """
    if size < 0:
        raise ValueError("negative size")
    return f"{size / 2**20:.2f} MiB"


def get_logger(name: str) -> logging.Logger:
    """Get a standard library logger under the grayai. namespace.

    Args:
        name: Logger name suffix. The grayai. prefix is added automatically.

    Returns:
        The logging.Logger named grayai.<name> with its existing configuration.
    """
    return logging.getLogger("grayai." + name)


class Stopwatch:
    """Start timing on construction and call elapsed() for seconds since creation. Accepts a custom
    clock.

    Args:
        clock: Zero-argument clock returning a time reading in seconds.
    """

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self.clock = clock
        self.start = clock()

    def elapsed(self) -> float:
        """Read the elapsed time.

        Returns:
            Seconds since construction as a float. Reading the clock leaves the start time
            unchanged.
        """
        return self.clock() - self.start
