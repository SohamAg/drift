"""Which runtime faults are active for the run on this context, and patching
a graph object so two runs of the same graph cannot see each other's fault.

Runtime faults (tool faults, ADR-0002; nested agent faults,
docs/design/nested_agent_faults.md) land while the graph runs, by wrapping
an object the compiled graph holds: a ToolNode's tool-call hook, a
subgraph node's function. Before this module each fault put its own
wrapper on that object and put the previous one back afterwards. That is
correct while drift runs one perturbation at a time, and wrong the moment
two runs of the same compiled graph overlap (a test runner, a server
handling two requests, a future parallel drift_test):

- run B's wrapper is installed over run A's, so A's fault also fires in B;
- A finishes first and restores the object it saw, removing B's wrapper
  while B is still running.

Here, instead:

- `activate(event)` records the event in a ContextVar for the block. An
  asyncio task, and LangGraph's executor threads for sync nodes, inherit
  the context of the run that started them, so a run sees exactly the
  events activated around it.
- `patched(obj, attr, make)` puts ONE dispatcher on `obj.attr`, built once
  from the original by `make(original)`, however many runs hold it; the
  original goes back when the last holder leaves. The dispatcher asks
  `active()` which events apply to this call.

See docs/design/concurrent_runtime_faults.md.
"""
from __future__ import annotations

import contextlib
import threading
from contextvars import ContextVar
from typing import Any, Callable, Iterator

_ACTIVE: ContextVar[tuple[Any, ...]] = ContextVar("drift_active_runtime_faults", default=())

_LOCK = threading.Lock()
# (id(obj), attr) -> [obj, original value, dispatcher, holders]
_SLOTS: dict[tuple[int, str], list[Any]] = {}


def active() -> tuple[Any, ...]:
    """The runtime faults activated for the run on this context, outermost first."""
    return _ACTIVE.get()


def is_active(event: Any) -> bool:
    return any(e is event for e in _ACTIVE.get())


@contextlib.contextmanager
def activate(event: Any) -> Iterator[Any]:
    """Make `event` active for code run in this context (and the tasks and
    executor calls it starts) until the block ends."""
    token = _ACTIVE.set(_ACTIVE.get() + (event,))
    try:
        yield event
    finally:
        _ACTIVE.reset(token)


@contextlib.contextmanager
def patched(obj: Any, attr: str, make: Callable[[Any], Any]) -> Iterator[Any]:
    """Hold `obj.attr` replaced by `make(original)` for the block. Holders
    share one dispatcher; the original is restored when the last leaves,
    whichever order they leave in."""
    key = (id(obj), attr)
    with _LOCK:
        slot = _SLOTS.get(key)
        if slot is None or slot[0] is not obj:
            original = getattr(obj, attr)
            slot = [obj, original, make(original), 0]
            _SLOTS[key] = slot
            setattr(obj, attr, slot[2])
        slot[3] += 1
    try:
        yield slot[2]
    finally:
        with _LOCK:
            slot[3] -= 1
            if slot[3] == 0:
                setattr(obj, attr, slot[1])
                _SLOTS.pop(key, None)


def original(obj: Any, attr: str) -> Any:
    """`obj.attr` as it was before any holder patched it."""
    with _LOCK:
        slot = _SLOTS.get((id(obj), attr))
        if slot is not None and slot[0] is obj:
            return slot[1]
    return getattr(obj, attr, None)


def holders(obj: Any, attr: str) -> int:
    """How many blocks hold `obj.attr` patched (0 when it is the original)."""
    with _LOCK:
        slot = _SLOTS.get((id(obj), attr))
        return slot[3] if slot is not None and slot[0] is obj else 0


__all__ = ["activate", "active", "holders", "is_active", "original", "patched"]
