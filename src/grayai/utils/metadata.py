"""Collect reproducible runtime details without exposing process settings."""

from __future__ import annotations

import json
import os
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any


def get_environment_info() -> dict[str, Any]:
    """Collect software versions and available hardware for an experiment.

    Returns:
        A JSON-compatible dictionary of OS, CPU architecture and logical count,
        Python, GrayAI, PyTorch, CUDA build, cuDNN and visible CUDA device names
        and memory in bytes. CPU-only runs have an empty GPU list.
    """
    import torch

    cuda = torch.cuda.is_available()
    gpus = []
    if cuda:
        for index in range(torch.cuda.device_count()):
            device = torch.cuda.get_device_properties(index)
            gpus.append({"name": device.name, "memory_bytes": device.total_memory})
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "grayai": version("grayai"),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cuda_available": cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "gpus": gpus,
    }


def save_metadata(output_dir: str | Path) -> Path:
    """Record the current UTC time and runtime environment as UTF-8 JSON.

    Args:
        output_dir: Experiment directory to create if missing. A previous metadata.json
            in this directory is replaced.

    Returns:
        Path to metadata.json with created_at and environment fields. Does not
        copy environment variables, credentials or command-line arguments.
    """
    path = Path(output_dir) / "metadata.json"
    data = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": get_environment_info(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
