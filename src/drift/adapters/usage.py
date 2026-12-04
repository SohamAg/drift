"""Token usage recorded per trace step.

drift normalises every langchain message to a small dict and drops
`usage_metadata` on purpose: it differs on every LLM call and would make
the `messages` field diverge on every perturbation. That also meant drift
could not say what a run cost. This module keeps the counts on a separate
channel: each trace record whose node wrote a model message gets

    "usage": {"input_tokens": 812, "output_tokens": 64, "total_tokens": 876,
              "calls": 1}

and nothing goes into the state, so divergence and detectors are unchanged.

A message is counted once per run. With `subgraphs=True` LangGraph reports
a sub-agent's model message twice: in the sub-agent's own step and again in
the parent node's update when the subgraph returns. `UsageCounter` keeps
the ids it has seen (falling back to object identity for messages without
an id) so the second sighting adds nothing.

Graphs run through plain `.invoke()` produce no trace and so no usage;
`run_usage()` returns None for them rather than a misleading zero.
"""
from __future__ import annotations

from typing import Any, Iterable

USAGE_KEYS = ("input_tokens", "output_tokens", "total_tokens")


def _usage_of(msg: Any) -> dict[str, int] | None:
    """Token counts on one raw langchain message, or None.

    `usage_metadata` is the provider-neutral field langchain fills for
    OpenAI, Anthropic and most others. Older OpenAI integrations only set
    `response_metadata["token_usage"]` with prompt/completion names; that
    is read as a fallback.
    """
    meta = getattr(msg, "usage_metadata", None)
    if isinstance(meta, dict) and any(k in meta for k in USAGE_KEYS):
        inp = int(meta.get("input_tokens") or 0)
        out = int(meta.get("output_tokens") or 0)
        total = int(meta.get("total_tokens") or (inp + out))
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": total}
    resp = getattr(msg, "response_metadata", None)
    tok = resp.get("token_usage") if isinstance(resp, dict) else None
    if isinstance(tok, dict) and ("prompt_tokens" in tok or "completion_tokens" in tok):
        inp = int(tok.get("prompt_tokens") or 0)
        out = int(tok.get("completion_tokens") or 0)
        total = int(tok.get("total_tokens") or (inp + out))
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": total}
    return None


def _iter_messages(value: Any, depth: int = 0) -> Iterable[Any]:
    """Raw message objects anywhere inside a node's update."""
    if depth > 24 or value is None or isinstance(value, (str, bytes, int, float, bool)):
        return
    if hasattr(value, "type") and hasattr(value, "content") and callable(getattr(value, "model_dump", None)):
        yield value
        return
    if isinstance(value, dict):
        for v in value.values():
            yield from _iter_messages(v, depth + 1)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _iter_messages(v, depth + 1)


def model_of(msg: Any) -> str:
    """The model that wrote `msg`, as the provider reported it
    (langchain-openai: response_metadata["model_name"]; langchain-anthropic:
    "model_name" or "model"). "" when not reported."""
    resp = getattr(msg, "response_metadata", None)
    if not isinstance(resp, dict):
        return ""
    return str(resp.get("model_name") or resp.get("model") or "")


class UsageCounter:
    """Counts each model message's tokens once per run."""

    def __init__(self) -> None:
        self._seen: set[Any] = set()

    def usage_for(self, update: Any) -> dict[str, int] | None:
        """Usage of the messages in `update` not counted before, summed;
        None when the update carried no new message with usage."""
        total = {k: 0 for k in USAGE_KEYS}
        calls = 0
        models: dict[str, dict[str, int]] = {}
        for msg in _iter_messages(update):
            u = _usage_of(msg)
            if u is None:
                continue
            key = getattr(msg, "id", None) or ("__obj__", id(msg))
            if key in self._seen:
                continue
            self._seen.add(key)
            calls += 1
            for k in USAGE_KEYS:
                total[k] += u[k]
            name = model_of(msg)
            if name:
                models[name] = add_usage(models.get(name), {**u, "calls": 1})  # type: ignore[assignment]
        if not calls:
            return None
        out: dict[str, Any] = {**total, "calls": calls}
        if models:
            out["models"] = models
        return out


def add_usage(a: dict[str, Any] | None, b: dict[str, Any] | None) -> dict[str, Any] | None:
    """Sum two usage dicts, including their per-model split ("models")."""
    if a is None:
        return _copy(b) if b else None
    if b is None:
        return _copy(a)
    out: dict[str, Any] = {k: int(a.get(k, 0)) + int(b.get(k, 0)) for k in (*USAGE_KEYS, "calls")}
    ma, mb = a.get("models") or {}, b.get("models") or {}
    if ma or mb:
        out["models"] = {m: add_usage(ma.get(m), mb.get(m)) for m in sorted(set(ma) | set(mb))}
    return out


def _copy(u: dict[str, Any]) -> dict[str, Any]:
    out = dict(u)
    if isinstance(u.get("models"), dict):
        out["models"] = {m: dict(v) for m, v in u["models"].items()}
    return out


def run_usage(trace: list[dict] | None) -> dict[str, int] | None:
    """Total tokens over one run's trace; None when no step recorded any
    (an invoke-only graph, or a graph with no model in it)."""
    out: dict[str, int] | None = None
    for rec in trace or []:
        if isinstance(rec, dict):
            out = add_usage(out, rec.get("usage"))
    return out


def usage_by_agent(trace: list[dict] | None) -> dict[str, dict[str, int]]:
    """Tokens per agent: the sub-agent name when the step has one, else
    the node name with any `parent/` prefix kept."""
    out: dict[str, dict[str, int]] = {}
    for rec in trace or []:
        if not isinstance(rec, dict) or not rec.get("usage"):
            continue
        who = rec.get("subagent") or rec.get("node") or "?"
        out[who] = add_usage(out.get(who), rec["usage"])  # type: ignore[assignment]
    return dict(sorted(out.items()))


__all__ = ["USAGE_KEYS", "UsageCounter", "add_usage", "model_of", "run_usage", "usage_by_agent"]
