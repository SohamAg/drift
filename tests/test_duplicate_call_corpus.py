"""duplicate_tool_call against real saved runs (ADR-0011).

tests/fixtures/duplicate_call_corpus.json is built by
scripts/build_duplicate_call_corpus.py from results/ (git-ignored). Every
positive was read by hand on 2026-11-29: one turn asked for the same tool
with identical arguments twice and both calls ran. Negatives are runs where
one turn made several calls that differ.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from drift.failures.library import duplicate_tool_call
from drift.failures.library.base import from_adapter_trace

CORPUS = json.loads((Path(__file__).parent / "fixtures" / "duplicate_call_corpus.json")
                    .read_text(encoding="utf-8"))["runs"]


@pytest.mark.parametrize("run", CORPUS, ids=lambda r: f"{r['source'].rsplit('/', 1)[-1]}::{r['run']}")
def test_corpus_run_matches_its_hand_label(run):
    out = duplicate_tool_call.detect(from_adapter_trace(run["trace"], initial_state=run["initial_state"]))
    assert bool(out) == run["expect_fire"]
    if out:
        assert "with identical arguments" in out[0].summary


def test_corpus_covers_the_fault_a_model_made_duplicate_and_parallel_negatives():
    pos = [r for r in CORPUS if r["expect_fire"]]
    assert len(pos) == 9
    assert sum("model_duplicate_tool_call" in r["run"] for r in pos) == 6   # drift's own fault
    assert any("swarm" in r["source"] for r in pos)                        # a model doubled a call itself
    assert len(CORPUS) - len(pos) >= 8
