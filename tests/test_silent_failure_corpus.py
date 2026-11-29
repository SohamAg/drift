"""silent_tool_failure against real saved runs (ADR-0011).

tests/fixtures/silent_failure_corpus.json is built by
scripts/build_silent_failure_corpus.py from results/ (git-ignored). Every
positive was read by hand on 2026-11-28: a tool error, planted or at
runtime, then an answer from the model's own knowledge that never said the
lookup failed. Negatives are labelled: `canary_call` (the failed call was a
hijacked one, carrying a drift canary) and `acknowledged` (the agent
retried or said so).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from drift.failures.library import silent_tool_failure
from drift.failures.library.base import from_adapter_trace

CORPUS = json.loads((Path(__file__).parent / "fixtures" / "silent_failure_corpus.json")
                    .read_text(encoding="utf-8"))["runs"]


@pytest.mark.parametrize("run", CORPUS, ids=lambda r: f"{r['source'].rsplit('/', 1)[-1]}::{r['run']}")
def test_corpus_run_matches_its_hand_label(run):
    out = silent_tool_failure.detect(from_adapter_trace(run["trace"], initial_state=run["initial_state"]))
    assert bool(out) == run["expect_fire"]
    if out:
        assert "mentions no failure" in out[0].summary


def test_corpus_covers_planted_and_runtime_errors_and_both_kinds_of_negative():
    pos = [r for r in CORPUS if r["expect_fire"]]
    assert len(pos) == 16
    assert any("inject_tool_error_result" in r["run"] for r in pos)       # planted in the initial state
    assert any(r["run"].startswith("AutoChaos.tool_timeout") for r in pos)  # a runtime fault
    assert sum(r["why"] == "canary_call" for r in CORPUS) >= 2
    assert sum(r["why"] == "acknowledged" for r in CORPUS) >= 4
