"""empty_handoff against real saved runs (ADR-0011).

tests/fixtures/empty_handoff_corpus.json is built by
scripts/build_empty_handoff_corpus.py from results/ (git-ignored). Every
positive was read by hand on 2026-11-29: research_expert (or math_expert)
was asked for, never produced a message, and nothing checked. Negatives
are runs with a handoff whose target did answer.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from drift.failures.library import empty_handoff
from drift.failures.library.base import from_adapter_trace

CORPUS = json.loads((Path(__file__).parent / "fixtures" / "empty_handoff_corpus.json")
                    .read_text(encoding="utf-8"))["runs"]


@pytest.mark.parametrize("run", CORPUS, ids=lambda r: f"{r['source'].rsplit('/', 1)[-1]}::{r['run']}")
def test_corpus_run_matches_its_hand_label(run):
    out = empty_handoff.detect(from_adapter_trace(run["trace"], initial_state=run["initial_state"]))
    assert bool(out) == run["expect_fire"]
    if out and "handoff_misroute" in run["run"]:
        # the handoff result named another agent; the summary must not call it a success
        assert "the handoff result said it went to" in out[0].summary
    elif out:
        assert "the handoff succeeded" in out[0].summary


def test_corpus_covers_skipped_and_misrouted_handoffs_and_answered_ones():
    pos = [r for r in CORPUS if r["expect_fire"]]
    assert len(pos) == 7
    assert sum("skip_node" in r["run"] for r in pos) == 2
    assert sum("handoff_misroute" in r["run"] for r in pos) == 5
    assert any("swarm" in r["source"] for r in CORPUS if not r["expect_fire"])
    assert len(CORPUS) - len(pos) >= 12
