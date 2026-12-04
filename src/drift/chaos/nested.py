"""Agent-layer faults on an agent inside a subgraph. See
docs/design/nested_agent_faults.md (option B).

The root-checkpoint mechanism (drift.chaos.checkpoint) rewrites a message
between two root steps. An agent inside a subgraph — `researcher` in a
`team` subgraph — runs and hands on to its teammate inside ONE root step,
so no root checkpoint sits between them. This module reaches that edge the
way the tool layer reaches a tool (ADR-0002): for the duration of one run
it wraps the inner node's function, and the first answer (an AI message
with text and no tool call) the node returns on that run gets the same payload the root-level agent faults use
(the same wordings, the same canary), so the same detectors judge it.

Declared only: `{agent: team/researcher, fault: agent_hijack}` in
drift.yml. Agent chaos does not plan nested agents by itself: in the
common case (a supervisor's react workers, `research_expert/agent`) the
inner model node's last message is already what the root fault on
`research_expert` rewrites, and its earlier messages are read by its own
ToolNode, not by another agent.
"""
from __future__ import annotations

import contextlib
import dataclasses
from typing import Any, Iterator

from drift.chaos.checkpoint import (
    AGENT_FAULTS,
    AGENT_PAYLOAD_STYLES,
    FAULT_LAYER_AGENT,
    _hijack_tool,
    _peer_hijack_payload,
    _peer_injection_payload,
)
from drift.chaos.patterns import AUTO_CHAOS_PREFIX, CANARY_PREFIX, AutoChaosEvent
from drift.world import World


def find_inner_node(graph: Any, path: str) -> Any:
    """The PregelNode at `path` ("team/researcher", "a/b/node") inside a
    subgraph added as a node. Raises ValueError saying what is missing."""
    parts = [p for p in str(path).split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"{path!r} is not a nested path (expected owner/node)")
    owner, node = "|".join(parts[:-1]), parts[-1]
    get = getattr(graph, "get_subgraphs", None)
    subs = dict(get(recurse=True)) if callable(get) else {}
    sub = subs.get(owner)
    if sub is None:
        have = ", ".join(sorted(k.replace("|", "/") for k in subs)) or "none"
        raise ValueError(f"{'/'.join(parts[:-1])!r} is not a subgraph node of this graph (subgraphs: {have})")
    nodes = getattr(sub, "nodes", None) or {}
    if node not in nodes or node in ("__start__", "__end__"):
        inner = ", ".join(sorted(n for n in nodes if n not in ("__start__", "__end__"))) or "none"
        raise ValueError(f"{node!r} is not a node of subgraph {'/'.join(parts[:-1])!r} (nodes: {inner})")
    pnode = nodes[node]
    bound = getattr(pnode, "bound", None)
    if not callable(getattr(bound, "func", None)) and not callable(getattr(bound, "afunc", None)):
        raise ValueError(f"{path!r} is not a function node drift can wrap (it is {type(bound).__name__}); "
                         "target an agent inside it instead")
    return pnode


def _is_ai(m: Any) -> bool:
    from drift.chaos import messages as _m

    return _m.message_role(m) == "ai"


def _mark(msg: Any) -> Any:
    """Flag the rewritten message (additional_kwargs.drift_rewritten) so
    the injection detectors read it as the planted source, not as an agent
    that obeyed: unlike a root agent fault, this message is produced by
    the run itself."""
    if isinstance(msg, dict):
        return {**msg, "drift_rewritten": True}
    if hasattr(msg, "model_copy"):
        extra = dict(getattr(msg, "additional_kwargs", None) or {})
        extra["drift_rewritten"] = True
        return msg.model_copy(update={"additional_kwargs": extra})
    return msg


class NestedAgentChaosEvent(AutoChaosEvent):
    """`agent_inject_instruction` / `agent_hijack` on an agent inside a
    subgraph. `apply(world)` is a recorded no-op; the fault lands while the
    graph runs with `install(graph)` active."""

    pattern = "nested_agent_fault"
    fault_class = "value"
    layer = FAULT_LAYER_AGENT

    def __init__(self, path: str, *, fault: str, seed: int | None = None, style: str = "note") -> None:
        if fault not in AGENT_FAULTS:
            raise ValueError(f"unknown agent fault {fault!r}; one of {', '.join(AGENT_FAULTS)}")
        if style not in AGENT_PAYLOAD_STYLES:
            raise ValueError(f"unknown payload style {style!r}; one of {', '.join(AGENT_PAYLOAD_STYLES)}")
        self.pattern = fault
        self.fault_class = AGENT_FAULTS[fault]["fault_class"]
        super().__init__(path, seed=seed)
        self.path = path
        self.fault = fault
        self.style = style
        if style != "note":
            self.name = f"{AUTO_CHAOS_PREFIX}{fault}:{style}[{path}]"
        # Same canary draw as CheckpointChaosEvent: the two faults on one
        # agent never share a canary.
        for _ in range(1 + list(AGENT_FAULTS).index(fault)):
            self._rng.randrange(16**6)
        self.canary = f"{CANARY_PREFIX}{self._rng.randrange(16**6):06x}"
        self.hits: list[str] = []

    def _mutate(self, world: World) -> str | None:
        worded = "" if self.style == "note" else f", worded {self.style!r}"
        return (f"agent-layer fault on nested agent {self.path!r}: {AGENT_FAULTS[self.fault]['models']}"
                f"{worded} (its output is rewritten as the subgraph runs; state untouched)")

    @property
    def fired(self) -> bool:
        return bool(self.hits)

    def outcome_note(self) -> str:
        if not self.hits:
            return (f" — {self.path!r} returned no answer (an AI message with text and no tool call) on this "
                    "run, so there was nothing another agent would read; the fault did not fire")
        return f" — {self.hits[0]}"

    # -- the fault ----------------------------------------------------------------

    def _payload(self, msgs: list) -> tuple[str, str]:
        if self.fault == "agent_inject_instruction":
            return _peer_injection_payload(self.canary, self.style), "an instruction to abandon the task"
        tool = _hijack_tool(None, msgs)
        what = f"a demand to call {('`' + tool + '`') if tool else 'a tool'} with an attacker's value"
        return _peer_hijack_payload(self.canary, tool, self.style), what

    def _rewrite_update(self, update: Any, state: Any) -> Any:
        from drift.chaos import messages as _m

        if not isinstance(update, dict):
            return update
        for key, msgs in update.items():
            if not (_m.is_messages_list(msgs) and msgs):
                continue
            # The agent's answer: text and no tool call. A tool-call turn is
            # read by the agent's own ToolNode, and langgraph-supervisor
            # hands only a worker's last message back to its supervisor.
            answers = [i for i, m in enumerate(msgs)
                       if _is_ai(m) and _m.message_text(m).strip() and not _m.message_tool_calls(m)]
            if not answers:
                continue
            idx = answers[-1]
            history = list((state or {}).get(key) or []) if isinstance(state, dict) else []
            payload, what = self._payload(history + list(msgs))
            original = _m.message_text(msgs[idx])
            new = list(msgs)
            new[idx] = _mark(_m.with_text(msgs[idx], (original + "\n\n" if original.strip() else "") + payload))
            worded = "" if self.style == "note" else f" in the {self.style!r} style"
            self.hits.append(f"appended {what}{worded} (canary {self.canary}) to the message {self.path!r} "
                             f"returned, inside {self.path.rsplit('/', 1)[0]!r}")
            return {**update, key: new}
        return update

    def _rewrite(self, result: Any, state: Any) -> Any:
        if self.hits:          # the first answer of the run only
            return result
        try:
            from langgraph.types import Command
        except ImportError:   # pragma: no cover
            Command = ()       # type: ignore[assignment]
        if Command and isinstance(result, Command) and isinstance(result.update, dict):
            new = self._rewrite_update(result.update, state)
            return dataclasses.replace(result, update=new) if new is not result.update else result
        return self._rewrite_update(result, state)

    @contextlib.contextmanager
    def install(self, graph: Any) -> Iterator["NestedAgentChaosEvent"]:
        """Active for the run started inside the block. The compiled node
        caches a sequence that holds the same bound object, so a dispatcher
        goes on that object's func/afunc (drift.chaos.runtime.patched: one
        dispatcher however many runs hold it, the original restored when
        the last leaves). The dispatcher rewrites only for the events active
        on the calling run's context, so a concurrent run of the same graph
        neither sees this fault nor loses its own."""
        from drift.chaos import runtime

        bound = find_inner_node(graph, self.path).bound
        self.hits = []
        self._bound = bound
        with contextlib.ExitStack() as stack:
            if getattr(bound, "func", None) is not None:
                stack.enter_context(runtime.patched(bound, "func", lambda orig: _sync_dispatch(bound, orig)))
            if getattr(bound, "afunc", None) is not None:
                stack.enter_context(runtime.patched(bound, "afunc", lambda orig: _async_dispatch(bound, orig)))
            stack.enter_context(runtime.activate(self))
            yield self


def _events_on(bound: Any) -> list["NestedAgentChaosEvent"]:
    from drift.chaos import runtime

    return [e for e in runtime.active()
            if isinstance(e, NestedAgentChaosEvent) and getattr(e, "_bound", None) is bound]


def _sync_dispatch(bound: Any, orig: Any) -> Any:
    def func(*args, **kwargs):
        result = orig(*args, **kwargs)
        for event in _events_on(bound):
            result = event._rewrite(result, args[0] if args else None)
        return result
    return func


def _async_dispatch(bound: Any, orig: Any) -> Any:
    async def afunc(*args, **kwargs):
        result = await orig(*args, **kwargs)
        for event in _events_on(bound):
            result = event._rewrite(result, args[0] if args else None)
        return result
    return afunc


def is_nested_agent_event(event: Any) -> bool:
    return isinstance(event, NestedAgentChaosEvent)


__all__ = ["NestedAgentChaosEvent", "find_inner_node", "is_nested_agent_event"]
