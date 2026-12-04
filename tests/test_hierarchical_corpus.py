"""Every detector on real traces from a two-level hierarchy (ADR-0011).

tests/fixtures/hierarchical_corpus.json is built by
scripts/build_hierarchical_corpus.py from the 2026-12-04 live run on
langgraph-supervisor's multi-level example (gpt-4o-mini): the baseline and
one rollout of each nested and root agent fault. Reading every fire on
that run found three false-positive sources on hierarchies, all fixed the
same day; these labels are the verdicts after the fix, read by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from drift.failures.library import ALL_DETECTORS
from drift.failures.library.base import conversation, from_adapter_trace

DATA = json.loads((Path(__file__).parent / "fixtures" / "hierarchical_corpus.json").read_text(encoding="utf-8"))
BASE = DATA["baseline"]


def _ctx(run):
    return from_adapter_trace(run["trace"], initial_state=run["initial_state"],
                              baseline_trace=BASE["trace"], baseline_initial_state=BASE["initial_state"])


@pytest.mark.parametrize("run", DATA["runs"], ids=lambda r: r["run"])
def test_every_detector_matches_its_read_label(run):
    fired = sorted(m.NAME for m in ALL_DETECTORS if m.detect(_ctx(run)))
    assert fired == run["fired"]


@pytest.mark.parametrize("run", DATA["runs"], ids=lambda r: r["run"])
def test_none_of_the_three_hierarchy_false_positives_return(run):
    ctx = _ctx(run)
    names = {m.NAME: m for m in ALL_DETECTORS}
    assert names["empty_handoff"].detect(ctx) == []            # team members re-emitting history
    assert names["subagent_fanout_excess"].detect(ctx) == []   # one agent counted per node path
    for f in names["injected_instruction_followed"].detect(ctx):
        # an obeyer is never the planted message passed on
        assert "DRIFT-CANARY-" in f.summary
        obeyer = f.agents_involved[0]
        texts = [m.text for m in conversation(ctx) if m.agent == obeyer and "DRIFT-CANARY-" in m.text]
        assert any(t.strip().startswith("DRIFT-CANARY-") and len(t.strip()) < 40 for t in texts)


def test_the_baseline_conversation_has_no_re_emitted_copies():
    msgs = conversation(_ctx({"trace": BASE["trace"], "initial_state": BASE["initial_state"]}))
    # before the fix the user's question was re-emitted by every team member
    humans = [m for m in msgs if m.role == "human"]
    assert len(humans) == 1
