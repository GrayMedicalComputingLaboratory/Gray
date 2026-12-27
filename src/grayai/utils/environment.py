"""Load local project settings into the current process."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from pathlib import Path


def activate_env(
    path: str | Path = ".env", *, keys: Iterable[str] | None = None, override: bool = False
) -> int:
    """Load selected environment variables before initializing application services.

    Args:
        path: UTF-8 dotenv file, relative to the current working directory by default.
        keys: One name or an iterable of names to load. None selects all assignments.
        override: Replace existing environment entries only when True.

    Returns:
        The number of assignments written to os.environ, or zero if the file is missing.
        Values are literal strings. Blank assignments are allowed, bare names are ignored,
        and shell commands and variable references are never evaluated.
    """
    logger = logging.getLogger("grayai.env")
    if not logger.hasHandlers():
        # Provide a visible default without configuring the application's root logger.
        logger = logging.Logger("grayai.env", logging.INFO)
        logger.addHandler(logging.StreamHandler())

    source = Path(path)
    if not source.exists():
        logger.warning("⚠️ %s not found, skipping environment setup", source.name)
        return 0
    if isinstance(keys, str):
        keys = [keys]
    selected = None if keys is None else set(keys)
    from dotenv import dotenv_values

    with source.open(encoding="utf-8-sig") as stream:
        values = dotenv_values(stream=stream, interpolate=False)

    loaded = skipped = 0
    for name, value in values.items():
        if value is None or (selected is not None and name not in selected):
            continue
        if not override and name in os.environ:
            skipped += 1
            continue
        os.environ[name] = value
        loaded += 1

    logger.info("🌎 %s | loaded %d | kept %d existing", source.name, loaded, skipped)
    return loaded
