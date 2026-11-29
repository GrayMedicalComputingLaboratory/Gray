"""Terminal color and font helpers for progress output."""

from __future__ import annotations


def blue_bold(text: str) -> str:
    """Return bold blue terminal text."""
    return f"\033[1;34m{text}\033[0m"


def red_bold(text: str) -> str:
    """Return bold red terminal text."""
    return f"\033[1;31m{text}\033[0m"


def green_bold(text: str) -> str:
    """Return bold green terminal text."""
    return f"\033[1;32m{text}\033[0m"
