"""handoff_dropped_tool_result against real saved runs (ADR-0011).

tests/fixtures/handoff_drop_corpus.json is built by
scripts/build_handoff_drop_corpus.py from results/ (git-ignored): the 4
swarm runs that crashed with INVALID_CHAT_HISTORY after a parallel search
and handoff (each read by hand), and runs from every system that made
handoff calls without dropping anything. Traces are kept whole, because
the detector reads each root step's state.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from drift.failures.library import handoff_dropped_tool_result as H
from drift.failures.library.base import from_adapter_trace

CORPUS = json.loads((Path(__file__).parent / "fixtures" / "handoff_drop_corpus.json").read_text(encoding="utf-8"))["runs"]


@pytest.mark.parametrize("run", CORPUS, ids=lambda r: f"{r['source'].rsplit('/', 1)[-1]}::{r['run']}")
def test_corpus_run_matches_its_hand_label(run):
    out = H.detect(from_adapter_trace(run["trace"], initial_state=run["initial_state"]))
    assert bool(out) == run["expect_fire"]
    if out:
        assert "'web_search' (it ran in research_expert/tools" in out[0].summary


def test_corpus_has_the_four_crashes_and_clean_swarm_handoffs():
    assert sum(r["expect_fire"] for r in CORPUS) == 4
    assert sum(1 for r in CORPUS if not r["expect_fire"] and "swarm" in r["source"]) >= 4
