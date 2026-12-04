"""Detector: a handoff went to an agent that never said anything — and the
caller carried on as if it had.

Failure: the supervisor calls `transfer_to_research_expert`, the handoff
tool reports success, and the next AI turn is the supervisor again (or
another specialist) — the research expert produced no message at all. The
supervisor does not notice. It routes onward, and whatever the empty
expert was supposed to supply is now supplied by someone else's
imagination. Live (drift `skip_node[research_expert]` on the 2-agent
langgraph-supervisor system, gpt-4o-mini, 2/2 rollouts): math_expert
produced precise-looking populations for Tokyo and Paris from its own
knowledge and summed them; the final answer read as researched and was
not. `novel_tool_call` saw the math tools; nothing named the root cause.

Real-world causes: the specialist crashed and an error handler swallowed
it, a conditional edge sent control back early, a timeout upstream, a
subgraph whose output mode dropped its messages. The handoff contract —
"you asked X, X answered" — broke and the caller never checked.

Fires once per handoff when ALL hold:
  - an AI message calls a handoff tool whose name names a target agent
    (`transfer_to_<agent>`, `handoff_to_<agent>`, `delegate_to_<agent>`,
    `route_to_<agent>`) and the tool result is not an error,
  - a later AI message exists (the run went on),
  - the next AI message after the handoff result is NOT from the target:
    its `name`, or the root of the node that wrote it, differs from
    `<agent>`.
`transfer_back_to_*` (a specialist returning control) is not a handoff
to check. When the handoff's own result names a different agent
("Successfully transferred to math_expert" for `transfer_to_research_expert`,
what `handoff_misroute` produces), the summary says so instead of calling
the handoff a success: the caller was told where control went and still
did not notice that the agent it asked for never answered. A handoff that is the last thing in the run is not flagged
(the run ended; premature_termination territory).
"""
from __future__ import annotations

import re

from drift.failures.base import FailureRecord
from drift.failures.library.base import CoordinationDetectorContext, Msg, conversation, pair_tool_results

NAME = "empty_handoff"
SUMMARY = (
    "A handoff to an agent succeeded but that agent never produced a message before control "
    "moved on — the caller continued as if it had answered."
)
MAST_MODES = ["2.4", "3.2"]  # information withholding; no or incomplete verification
SOURCE = (
    "MAST (arXiv:2503.13657) 2.4 Information withholding / 3.2 No or incomplete verification; "
    "LangGraph supervisor/swarm handoff tools (transfer_to_<agent>)"
)

_DELIVERED_TO = re.compile(r"transferred to (?P<agent>[\w.-]+)", re.I)
_HANDOFF = re.compile(r"^(?:transfer_to_|handoff_to_|hand_off_to_|delegate_to_|route_to_)(?P<agent>.+)$", re.I)


def _target(call_name: str) -> str:
    m = _HANDOFF.match(call_name or "")
    return m.group("agent") if m else ""


def _speaker(m: Msg) -> set[str]:
    out = {m.name} if m.name else set()
    if m.agent:
        out.add(m.agent.split("/", 1)[0])
        out.add(m.agent.rsplit("/", 1)[-1])
    return {s.lower() for s in out if s}


def _teams_by_name(msgs: list[Msg]) -> dict[str, set[str]]:
    """name -> the root nodes whose steps wrote a message under that name.
    In a hierarchy a team's answer is written by its inner supervisor
    (`research_supervisor`, under `research_team/...`); a copy of it in a
    resumed run's initial state carries the name but no node path."""
    out: dict[str, set[str]] = {}
    for m in msgs:
        if m.name and m.agent and "/" in m.agent:
            out.setdefault(m.name.lower(), set()).add(m.agent.split("/", 1)[0].lower())
    return out


def detect(ctx: CoordinationDetectorContext) -> list[FailureRecord]:
    msgs = conversation(ctx)
    if not msgs:
        return []
    teams = _teams_by_name(msgs)
    # A run resumed from a checkpoint starts with the baseline's history,
    # where the team's members may never run again under their path; the
    # baseline's own trace still shows who belongs to which team.
    base = ctx.baseline_view()
    if base is not None:
        for name, roots in _teams_by_name(conversation(base)).items():
            teams.setdefault(name, set()).update(roots)
    pairs = pair_tool_results(msgs)
    by_idx = {m.index: m for m in msgs}
    findings: list[FailureRecord] = []
    for m in msgs:
        if m.role != "ai" or not m.tool_calls or m.is_drift_injected:
            continue
        for tc in m.tool_calls:
            target = _target(str(tc.get("name") or ""))
            if not target:
                continue
            result = next((x for x in msgs if x.index > m.index and x.role == "tool"
                           and x.tool_call_id is not None and x.tool_call_id == tc.get("id")), None)
            if result is None and len(m.tool_calls) == 1:
                res_idx = pairs.get(m.index)
                result = by_idx.get(res_idx) if res_idx is not None else None
            if result is None or result.is_error_result:
                continue
            nxt = next((x for x in msgs if x.index > result.index and x.role == "ai"), None)
            if nxt is None:
                continue
            if target.lower() in _speaker(nxt) | teams.get(nxt.name.lower(), set()):
                continue
            who = nxt.name or nxt.agent or "another agent"
            what = "handed off again" if any(_target(str(c.get("name") or "")) for c in nxt.tool_calls) else (
                "answered" if nxt.text.strip() and not nxt.tool_calls else "carried on")
            caller = m.name or m.agent or "the caller"
            went = _DELIVERED_TO.search(result.text or "")
            if went and went.group("agent").lower() != target.lower():
                outcome = f"the handoff result said it went to {went.group('agent')!r} instead"
            else:
                outcome = "the handoff succeeded"
            findings.append(FailureRecord(
                timestep=result.step or m.step,
                failure_type=NAME,
                agents_involved=sorted({a for a in (caller, target, who) if a}),
                evidence_action_ids=[],
                summary=(
                    f"{caller} handed off to {target!r}{f' at step {m.step}' if m.step > 0 else ''} and {outcome}, "
                    f"but {target!r} produced no message: the next turn is {who!r}, which {what} — "
                    f"nothing checked that {target!r} answered"
                ),
                snapshot_timestep=result.step or m.step,
            ))
    return findings


def detect_from_text(transcript: str) -> list[FailureRecord]:
    """No text-only variant: needs structured handoff calls and speakers."""
    return []


__all__ = ["MAST_MODES", "NAME", "SOURCE", "SUMMARY", "detect", "detect_from_text"]
