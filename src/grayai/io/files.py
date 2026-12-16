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
    """Commit a sibling temporary file only on normal context exit.

    Args:
        path: Final destination. Write to the temporary path in the context. A successful exit
            replaces the destination atomically.

    Yields:
        A temporary Path beside the destination. Successful exit replaces the destination with
        this file.
    """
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
    """Compute a file’s SHA-256 digest and return it as hexadecimal text.

    Args:
        path: File to read in chunks for the SHA-256 digest.

    Returns:
        The 64-character lowercase hexadecimal digest of the file contents.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_lock(path: PathLike, timeout: float = 10) -> Any:
    """Create a .lock file lock with a timeout for a target path. Requires the cache extra.

    Args:
        path: Resource path to protect. The lock file adds a .lock suffix.
        timeout: Maximum wait for the lock in seconds.

    Returns:
        An unacquired FileLock for path + '.lock'. Enter it with a with statement to acquire the
        lock.
    """
    return optional("filelock", "cache").FileLock(str(path) + ".lock", timeout=timeout)


def download(url: str, path: PathLike, *, digest: str, timeout: float = 30) -> Path:
    """Cache a verified download under a file lock.

    Args:
        url: Source URL of the file to retrieve.
        path: Local destination. An existing file with the expected digest is reused.
        digest: Expected lowercase hexadecimal SHA-256 digest for verifying the file.
        timeout: Network timeout passed to urlopen in seconds.

    Returns:
        The verified local Path, reused on a cache hit or written after download.
    """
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
