"""max_tokens gate rule, and token growth through the regression rule."""
from __future__ import annotations

import pytest

from drift.gate import evaluate, parse_rules


def _usage(total: int) -> dict:
    return {"input_tokens": total - 10, "output_tokens": 10, "total_tokens": total, "calls": 1}


def _shaped(base_tokens: int | None, pert_tokens: list[int | None], top: bool = True) -> dict:
    def run(tokens):
        trace = [{"step": 1, "node": "agent", "update": {}, "usage": _usage(tokens)}] if tokens else [
            {"step": 1, "node": "agent", "update": {}}]
        return {"trace": trace, "token_usage": _usage(tokens) if tokens else None}

    shaped = {
        "graph_name": "g",
        "baseline": {"crashed": False, **run(base_tokens)},
        "perturbations": [
            {"event_name": f"p{i}", "crashed": False, "diverged": False, "fault_fired": None, **run(t)}
            for i, t in enumerate(pert_tokens)
        ],
    }
    total = sum(t for t in [base_tokens, *pert_tokens] if t)
    if top:
        shaped["token_usage"] = _usage(total) if total else None
    return shaped


def test_parse_accepts_whole_numbers_with_underscores():
    # commas separate rules, so "1,000" is two tokens; underscores group digits
    assert parse_rules(["max_tokens=200_000", "max_tokens=1000"]) == ["max_tokens=200_000", "max_tokens=1000"]
    for bad in ("max_tokens=", "max_tokens=0", "max_tokens=1.5", "max_tokens=-3", "max_tokens=lots"):
        with pytest.raises(ValueError):
            parse_rules([bad])


def test_max_tokens_fails_over_budget_and_passes_under():
    shaped = _shaped(1000, [1200, 900])
    rep = evaluate(shaped, ["max_tokens=3000"])
    assert not rep.passed
    assert "3,100 tokens > 3,000" in rep.violations[0].summary
    assert evaluate(shaped, ["max_tokens=3100"]).passed


def test_max_tokens_sums_traces_when_the_file_has_no_top_level_total():
    shaped = _shaped(1000, [1200, 900], top=False)
    assert not evaluate(shaped, ["max_tokens=3000"]).passed


def test_max_tokens_skips_with_a_note_when_nothing_recorded_usage():
    rep = evaluate(_shaped(None, [None]), ["max_tokens=10"])
    assert rep.passed
    assert any("max_tokens skipped" in n for n in rep.notes)


def test_max_tokens_ignores_faults_that_were_not_applied():
    shaped = _shaped(1000, [1200], top=False)
    shaped["perturbations"].append({
        "event_name": "never", "fault_fired": False,
        "trace": [{"step": 1, "node": "a", "update": {}, "usage": _usage(99999)}],
    })
    assert evaluate(shaped, ["max_tokens=3000"]).passed


def test_regression_rule_sees_baseline_token_growth():
    before = _shaped(1000, [1000])
    after = _shaped(2500, [1000])
    rep = evaluate(after, ["regression"], previous=before)
    assert not rep.passed
    assert "tokens" in rep.violations[0].summary
