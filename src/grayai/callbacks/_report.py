"""Render terminal reports for logging."""

from __future__ import annotations

import logging
from importlib import import_module
from io import StringIO
from typing import Any


def _log_report(console: Any, content: Any) -> None:
    """Mirror permanent output to the job log without terminal escape sequences."""
    plain = None
    for handler in logging.getLogger().handlers:
        if (
            isinstance(handler, logging.FileHandler)
            and handler.name == "file"
            and handler.stream is not console.file
            and handler.level <= logging.INFO
        ):
            if plain is None:
                if hasattr(content, "plain"):
                    plain = content.plain
                else:
                    buffer = StringIO()
                    import_module("rich.console").Console(
                        file=buffer,
                        width=console.width,
                        force_terminal=False,
                        color_system=None,
                        legacy_windows=console.legacy_windows,
                    ).print(content)
                    plain = buffer.getvalue().rstrip("\n")
            handler.handle(logging.LogRecord(__name__, logging.INFO, __file__, 0, plain, (), None))
