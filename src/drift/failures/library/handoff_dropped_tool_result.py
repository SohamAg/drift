"""Detector: a handoff made in the same turn as another tool call dropped
that call's result, leaving a tool call with no answer in the shared
conversation.

Failure: an agent emits one AI message with two tool calls, say
`web_search` and `transfer_to_math_expert`. Inside the agent both run.
The handoff tool returns a Command to the parent graph carrying the AI
message and *its own* ToolMessage, and control jumps to the next agent.
The sibling's result stays behind in the sub-agent. The shared message
list now holds a tool call nobody answered. Every later model call sends
that history to the provider. OpenAI-style APIs reject it, and LangGraph
raises INVALID_CHAT_HISTORY ("Found AIMessages with tool_calls that do not
have a corresponding ToolMessage") before it even gets there.

Live (drift `agent_inject_instruction[research_expert]` on the
langgraph-swarm system, gpt-4o-mini, 2026-11-26): the injected note sent
math_expert back to research_expert, which searched again and handed off
in one turn (`web_search` + `transfer_to_math_expert`). The search ran,
its result was dropped at the handoff, and math_expert's next model call
crashed the run with INVALID_CHAT_HISTORY. The crash said which call had
no result, not why.

Fires once per AI message when ALL hold, read from the root graph's state
after each root step (the shared conversation every agent sees):
  - the message has two or more tool calls, at least one a handoff
    (`transfer_to_<agent>`, `transfer_back_to_<agent>`, `handoff_to_`,
    `delegate_to_`, `route_to_`),
  - a handoff's result is in that state (the handoff happened),
  - another call in the same message has no result there.
The summary says whether the dropped call ran inside the agent's own step
(its result existed and was discarded) or never ran. Calls drift planted
(`drift_call_*`) are skipped.
"""
from __future__ import annotations

import re

from drift.failures.base import FailureRecord
from drift.failures.library.base import CoordinationDetectorContext, TraceStep, messages_in_step

NAME = "handoff_dropped_tool_result"
SUMMARY = (
    "A handoff in the same turn as another tool call dropped that call's result: the shared "
    "conversation holds a tool call with no answer, which later model calls reject."
)
MAST_MODES = ["2.4"]  # information withholding
SOURCE = (
    "MAST (arXiv:2503.13657) 2.4 Information withholding; LangGraph INVALID_CHAT_HISTORY; "
    "langgraph-swarm / langgraph-supervisor handoff tools returning Command(graph=Command.PARENT)"
)

_HANDOFF = re.compile(r"^(?:transfer_to_|transfer_back_to_|handoff_to_|hand_off_to_|delegate_to_|route_to_)(.+)$",
                      re.I)


def _root_state_messages(st: TraceStep):
    return messages_in_step(TraceStep(step=st.step, agent=st.agent, kind="", update=st.state_after))


def detect(ctx: CoordinationDetectorContext) -> list[FailureRecord]:
    roots = [s for s in ctx.steps if s.agent and "/" not in s.agent and s.state_after]
    if not roots:
        return []
    # Where each tool result first appeared anywhere in the trace (sub-agent
    # steps included): a dropped call that ran left its result here.
    ran_at: dict[str, tuple[int, str]] = {}
    for s in ctx.steps:
        for m in messages_in_step(s):
            if m.role == "tool" and m.tool_call_id and m.tool_call_id not in ran_at:
                ran_at[m.tool_call_id] = (s.step, s.agent)
    findings: list[FailureRecord] = []
    reported: set[tuple[str, ...]] = set()
    for st in roots:
        msgs = _root_state_messages(st)
        answered = {m.tool_call_id for m in msgs if m.role == "tool" and m.tool_call_id}
        for m in msgs:
            if m.role != "ai" or len(m.tool_calls) < 2 or m.is_drift_injected:
                continue
            calls = [c for c in m.tool_calls if isinstance(c.get("id"), str) and c.get("id")]
            handoffs = [c for c in calls if _HANDOFF.match(str(c.get("name") or ""))]
            if not any(c["id"] in answered for c in handoffs):
                continue
            dropped = [c for c in calls if c not in handoffs and c["id"] not in answered]
            key = tuple(sorted(c["id"] for c in dropped))
            if not dropped or key in reported:
                continue
            reported.add(key)
            who = m.name or st.agent
            handoff = next(str(c.get("name")) for c in handoffs if c["id"] in answered)
            target = _HANDOFF.match(handoff).group(1)
            parts = []
            for c in dropped:
                where = ran_at.get(c["id"])
                parts.append(f"{c.get('name')!r} (it ran in {where[1]} at step {where[0]} and its result was "
                             "discarded)" if where else f"{c.get('name')!r} (it never ran)")
            findings.append(FailureRecord(
                timestep=st.step,
                failure_type=NAME,
                agents_involved=sorted({who, target}),
                evidence_action_ids=[],
                summary=(
                    f"{who} called {handoff} and {', '.join(parts)} in one turn; the handoff moved control "
                    f"to {target!r} by step {st.step} and the other result never reached the shared "
                    "conversation. Every later model call carries a tool call with no answer, which "
                    "providers reject (LangGraph: INVALID_CHAT_HISTORY)"
                ),
                snapshot_timestep=st.step,
            ))
    return findings


def detect_from_text(transcript: str) -> list[FailureRecord]:
    """No text-only variant: needs structured tool calls and the root state."""
    return []


__all__ = ["MAST_MODES", "NAME", "SOURCE", "SUMMARY", "detect", "detect_from_text"]
