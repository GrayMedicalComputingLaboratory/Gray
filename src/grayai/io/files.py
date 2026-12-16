"""GrayAI io files utilities."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from grayai.utils import optional

PathLike = str | Path


@contextmanager
def atomic_path(path: PathLike) -> Iterator[Path]:
    """Commit a sibling temporary file only on normal context exit."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=dest.parent, suffix=dest.suffix)
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def sha256(path: PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_lock(path: PathLike, timeout: float = 10) -> Any:
    return optional("filelock", "cache").FileLock(str(path) + ".lock", timeout=timeout)


def download(url: str, path: PathLike, *, digest: str, timeout: float = 30) -> Path:
    """Cache a verified download under a file lock."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path):
        if dest.exists() and sha256(dest) == digest:
            return dest
        with atomic_path(dest) as tmp:
            with urlopen(url, timeout=timeout) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
            if sha256(tmp) != digest:
                raise ValueError("checksum mismatch")
    return dest
