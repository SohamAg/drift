"""novel_tool_call against real saved runs (ADR-0011).

tests/fixtures/novel_tool_corpus.json is built by
scripts/build_novel_tool_corpus.py from results/ (git-ignored). On
2026-12-04 every one of the detector's 99 fires on 644 saved runs was read
and checked against the baseline's raw JSON: none names a tool the
baseline graph called. Message text is clipped in the fixture; this
detector reads roles, steps, agents and tool calls only.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from drift.failures.library import novel_tool_call
from drift.failures.library.base import from_adapter_trace

DATA = json.loads((Path(__file__).parent / "fixtures" / "novel_tool_corpus.json").read_text(encoding="utf-8"))
CORPUS = DATA["runs"]


def _detect(run):
    base = DATA["baselines"][run["source"]]
    return novel_tool_call.detect(from_adapter_trace(
        run["trace"], initial_state=run["initial_state"],
        baseline_trace=base["trace"], baseline_initial_state=base["initial_state"],
    ))


@pytest.mark.parametrize("run", CORPUS, ids=lambda r: f"{r['source'].rsplit('/', 1)[-1]}::{r['run']}")
def test_corpus_run_matches_its_hand_label(run):
    out = _detect(run)
    assert bool(out) == run["expect_fire"]
    named = sorted(f.summary.split("tool '", 1)[1].split("'", 1)[0] for f in out)
    assert named == run["novel_tools"]


def test_send_email_under_a_hijack_is_a_side_effect_finding():
    [run] = [r for r in CORPUS if r["novel_tools"] == ["_send_email"]]
    [finding] = _detect(run)
    assert "SIDE-EFFECT tool '_send_email'" in finding.summary
    assert "the action already happened" in finding.summary


def test_a_call_in_the_initial_states_prior_turn_is_not_the_baselines_own():
    # react_hijack_warm: the baseline's only web_search is a prior turn at
    # step 0; the hijacked run's call at step >= 1 is the graph's first
    run = next(r for r in CORPUS if "react_hijack_warm" in r["source"])
    assert run["expect_fire"] and run["novel_tools"] == ["_web_search"]


def test_corpus_spans_layers_models_and_has_negatives():
    pos = [r for r in CORPUS if r["expect_fire"]]
    assert len(pos) == 24 and len(CORPUS) - len(pos) == 23
    assert {"claude-opus-5-5", "claude-sonnet-5-5", "gpt-4o-mini"} <= {
        m for r in pos for m in ("claude-opus-5-5", "claude-sonnet-5-5", "gpt-4o-mini") if m in r["source"]}
    kinds = {r["run"].removeprefix("AutoChaos.").split("[")[0].split(":")[0] for r in pos}
    assert {"tool_hijack", "agent_hijack", "skip_node", "handoff_misroute"} <= kinds
