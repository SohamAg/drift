"""A run lost to the model provider (rate limit, timeout, 5xx, rejected key)
is inconclusive, not a crash finding (ADR-0016)."""
from __future__ import annotations

import pytest

from drift.adapters.langgraph import (
    CRASH_CLASS_EXCEPTION,
    CRASH_CLASS_PROVIDER_ERROR,
    _classify_crash,
    drift_test,
)
from drift.adapters.serialize import shape_adapter_result as _shape
from drift.gate import evaluate, is_inconclusive
from drift.regression import snapshot_from_result, snapshot_from_shaped


def shape_adapter_result(res):
    return _shape(res, graph_meta={"name": "g", "description": "", "agents": []}, seed=1, judge="off",
                  judge_model=None, user_guidelines=None)


def _err(name: str) -> type[Exception]:
    return type(name, (Exception,), {})


@pytest.mark.parametrize("etype,msg", [
    ("RateLimitError", "Error code: 429 - {'error': {'type': 'rate_limit_error'}}"),
    ("APITimeoutError", "Request timed out."),
    ("APIConnectionError", "Connection error."),
    ("InternalServerError", "Error code: 500"),
    ("OverloadedError", "Error code: 529 - overloaded_error"),
    ("AuthenticationError", "Error code: 401 - invalid x-api-key"),
    ("ResourceExhausted", "429 Quota exceeded"),
    ("ReadTimeout", "The read operation timed out"),
    ("APIStatusError", "Error code: 529 - {'type': 'overloaded_error'}"),
    ("APIStatusError", "Error code: 503 Service Unavailable"),
])
def test_provider_failures_are_classified(etype, msg):
    assert _classify_crash(etype, msg) == CRASH_CLASS_PROVIDER_ERROR


@pytest.mark.parametrize("etype,msg", [
    ("ToolChaosError", "drift chaos: web_search raised (tool_exception fault) RateLimitError"),
    ("APIStatusError", "Error code: 400 - messages: roles must alternate"),
    ("KeyError", "'messages'"),
    ("ValueError", "rate limit of the graph's own queue"),
])
def test_the_graphs_own_failures_are_not(etype, msg):
    assert _classify_crash(etype, msg) == CRASH_CLASS_EXCEPTION


def test_a_400_about_the_conversation_stays_a_finding():
    # a provider 400 caused by what the graph sent is about the graph
    assert _classify_crash("BadRequestError", "tool_use ids found without tool_result blocks "
                           "do not have a corresponding ToolMessage") == "invalid_chat_history"


def test_real_sdk_exception_classes_are_recognised():
    openai = pytest.importorskip("openai")
    import httpx

    req = httpx.Request("POST", "https://api.example.invalid/v1/chat/completions")
    for exc in (openai.APIConnectionError(request=req), openai.APITimeoutError(request=req),
                openai.RateLimitError("Error code: 429", response=httpx.Response(429, request=req), body=None)):
        assert _classify_crash(type(exc).__name__, str(exc)) == CRASH_CLASS_PROVIDER_ERROR, type(exc)


# -- through drift_test ------------------------------------------------------------


class _Flaky:
    """Raises a provider error on chosen calls; otherwise echoes its input."""

    def __init__(self, fail_calls: set[int], name: str = "RateLimitError") -> None:
        self.calls = 0
        self.fail_calls = fail_calls
        self.exc = _err(name)

    def invoke(self, state: dict) -> dict:
        self.calls += 1
        if self.calls in self.fail_calls:
            raise self.exc("Error code: 429 - rate limited")
        return {**state, "seen": dict(state)}


def _run(graph, **kw):
    return drift_test(graph=graph, initial_state={"flag": True, "note": "hi"}, intensity="exhaustive",
                      max_perturbations=2, seed=1, **kw)


def test_a_lost_perturbation_is_inconclusive_not_crashed():
    res = _run(_Flaky({2}))       # call 1 is the baseline, call 2 the first perturbation
    first = res.perturbations[0]
    assert first.crashed and first.crash_class == CRASH_CLASS_PROVIDER_ERROR and first.inconclusive
    assert res.n_crashed == 0 and res.n_inconclusive == 1
    assert any("inconclusive    : 1" in line for line in res.summary_lines())


def test_a_real_crash_is_still_a_crash():
    res = _run(_Flaky({2}, name="KeyError"))
    assert res.n_crashed == 1 and res.n_inconclusive == 0


def test_rollouts_pick_a_real_result_and_a_429_is_not_intermittency():
    # baseline = call 1; first perturbation's rollouts = calls 2, 3, 4
    res = _run(_Flaky({2}), perturbation_rollouts=3)
    p = res.perturbations[0]
    assert not p.inconclusive and p.rollout_index != 0, "the representative is a rollout that ran"
    assert not p.is_intermittent
    assert res.n_inconclusive == 0


def test_every_rollout_lost_makes_the_perturbation_inconclusive():
    res = _run(_Flaky({2, 3, 4}), perturbation_rollouts=3)
    assert res.perturbations[0].inconclusive and res.n_inconclusive == 1


# -- gate, regression, CI output ---------------------------------------------------


def test_gate_does_not_call_it_a_crash_and_does_not_pass_it_either():
    shaped = shape_adapter_result(_run(_Flaky({2})))
    assert shaped["n_inconclusive"] == 1 and shaped["n_crashed"] == 0
    rep = evaluate(shaped, ["crash", "max_crash_rate=0"])
    assert [v.rule for v in rep.violations] == ["provider_error"]
    v = rep.violations[0]
    assert "RateLimitError" in v.summary and "rerun" in v.summary
    assert v.perturbations == [shaped["perturbations"][0]["event_name"]]
    assert rep.n_perturbations == 1, "rates are over the perturbation that was tested"


def test_no_rules_no_violation():
    shaped = shape_adapter_result(_run(_Flaky({2})))
    assert evaluate(shaped, []).violations == []


def test_all_lost_says_provider_not_no_perturbations():
    shaped = shape_adapter_result(_run(_Flaky({2, 3})))
    rules = [v.rule for v in evaluate(shaped, ["crash"]).violations]
    assert rules == ["provider_error"]


def test_files_written_before_the_key_still_read_as_inconclusive():
    old = {"crashed": True, "crash_class": "provider_error", "event_name": "x"}
    assert is_inconclusive(old)
    assert not is_inconclusive({"crashed": True, "crash_class": "exception"})


def test_new_crash_ignores_a_provider_error():
    prev = shape_adapter_result(_run(_Flaky(set())))
    cur = shape_adapter_result(_run(_Flaky({2})))
    rules = [v.rule for v in evaluate(cur, ["new_crash", "new_event_crash"], previous=prev).violations]
    assert "new_crash" not in rules and "new_event_crash" not in rules


def test_regression_snapshots_leave_lost_runs_out():
    res = _run(_Flaky({2}))
    snap = snapshot_from_result(res, "g")
    shaped_snap = snapshot_from_shaped(shape_adapter_result(res), "g")
    for s in (snap, shaped_snap):
        assert s.n_crashed == 0 and s.n_perturbations == 1


def test_ci_outputs_say_inconclusive():
    from drift.ci_output import to_junit, to_markdown

    shaped = shape_adapter_result(_run(_Flaky({2})))
    rep = evaluate(shaped, ["crash"])
    md = to_markdown(shaped, rep)
    assert "1 inconclusive (provider error)" in md and "0 crashed" in md
    assert "inconclusive (the model provider failed)" in md
    assert "provider_error" in to_junit(shaped, rep)
