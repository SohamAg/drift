"""Shared by the corpus builders: shrink a saved trace to what the detectors read."""
from __future__ import annotations

from drift.chaos import messages as _m


def _placeholder_state(state):
    # conversation() reads only how many messages state_after holds (to tell
    # a node's new messages from a subgraph re-emit), so keep the count and
    # the roles, not the text: the full history at every step is quadratic.
    if not isinstance(state, dict):
        return state
    return {k: ([{"type": _m.message_role(x) or "ai", "content": ""} for x in v]
                if _m.is_messages_list(v) else None) for k, v in state.items() if _m.is_messages_list(v)}


def slim(trace):
    out = []
    for s in trace:
        r = {k: s.get(k) for k in ("step", "node", "update") if k in s}
        if "state_after" in s:
            r["state_after"] = _placeholder_state(s["state_after"])
        out.append(r)
    return out
