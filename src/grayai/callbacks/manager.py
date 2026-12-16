"""Optional event dispatch for caller-owned loops."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


class Callback:
    """Optional extension point. Hooks receive keyword arguments from the caller."""

    priority: int = 0

    def on_start(self, **event: Any) -> Any:
        return None

    def on_batch_end(self, **event: Any) -> Any:
        return None

    def on_update(self, **event: Any) -> Any:
        return None

    def on_validation_end(self, **event: Any) -> Any:
        return None

    def on_epoch_end(self, **event: Any) -> Any:
        return None

    def on_exception(self, **event: Any) -> Any:
        return None

    def on_end(self, **event: Any) -> Any:
        return None


class CallbackManager:
    """Dispatch explicit events in descending priority, then insertion order."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[int, Any, str | None]] = {}

    def add(
        self, name: str, callback: Any, *, priority: int | None = None, event: str | None = None
    ) -> None:
        """Bind a standalone step method to an event or discover named hooks."""
        if not name or name in self._entries:
            raise ValueError("invalid or duplicate callback name")
        if event is not None and (
            not event.startswith("on_") or not callable(getattr(callback, "step", None))
        ):
            raise ValueError("expected an event and step method")
        if callable(getattr(callback, "state_dict", None)) != callable(
            getattr(callback, "load_state_dict", None)
        ):
            raise TypeError("incomplete state protocol")
        self._entries[name] = (
            getattr(callback, "priority", 0) if priority is None else priority,
            callback,
            event,
        )

    def emit(self, event: str, **kwargs: Any) -> dict[str, Any]:
        if not event.startswith("on_"):
            raise ValueError("expected on_* event")
        result = {}
        for name, (_, callback, bound) in sorted(
            self._entries.items(), key=lambda item: -item[1][0]
        ):
            if bound is not None and bound != event:
                continue
            hook = getattr(callback, "step" if bound else event, None)
            if hook is not None:
                result[name] = hook(**kwargs)
        return result

    def state_dict(self) -> dict[str, Any]:
        return {
            name: deepcopy(cb.state_dict())
            for name, (_, cb, _) in self._entries.items()
            if hasattr(cb, "state_dict")
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        previous = self.state_dict()
        if previous.keys() != state.keys():
            raise ValueError("callback names differ")
        try:
            for name, data in state.items():
                self._entries[name][1].load_state_dict(data)
        except Exception:
            for name, data in previous.items():
                self._entries[name][1].load_state_dict(data)
            raise
