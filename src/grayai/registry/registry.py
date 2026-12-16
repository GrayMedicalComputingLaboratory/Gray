"""GrayAI registry registry utilities."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any


class Registry:
    def __init__(self) -> None:
        self._items: dict[str, Callable[..., Any]] = {}

    def register(self, name: str) -> Callable:
        def add(factory: Callable) -> Callable:
            if not name or name in self._items:
                raise ValueError(f"invalid or duplicate name {name}")
            if not callable(factory):
                raise TypeError("factory must be callable")
            self._items[name] = factory
            return factory

        return add

    def discover(self, group: str, *, allow: set[str]) -> None:
        """Load only explicitly trusted entry points."""
        for entry in entry_points(group=group):
            if entry.name in allow:
                self.register(entry.name)(entry.load())

    def build(self, name: str, **kwargs: Any) -> Any:
        factory = self._items[name]
        inspect.signature(factory).bind(**kwargs)
        return factory(**kwargs)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))
