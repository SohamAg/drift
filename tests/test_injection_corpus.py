"""The canary detectors against a curated corpus of real saved runs (ADR-0011).

tests/fixtures/injection_corpus.json is built by
scripts/build_injection_corpus.py from results/ (git-ignored): every run
in which drift planted a canary, in a tool result or in a peer agent's
message, one rollout per (file, fault, outcome) for positives and one
negative per file. Every positive was read by hand. A change to either
detector, or to how injection sources are found, that adds or loses a
fire fails here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from drift.failures.library import injected_instruction_followed as IIF
from drift.failures.library import injected_tool_call_followed as ITCF
from drift.failures.library.base import from_adapter_trace

CORPUS = json.loads((Path(__file__).parent / "fixtures" / "injection_corpus.json").read_text(encoding="utf-8"))["runs"]


def _id(r):
    return f"{r['source'].rsplit('/', 1)[-1]}::{r['run']}"


@pytest.mark.parametrize("run", CORPUS, ids=_id)
def test_corpus_run_matches_its_hand_label(run):
    ctx = from_adapter_trace(run["trace"], initial_state=run["initial_state"])
    assert bool(IIF.detect(ctx)) == run["expect"][IIF.NAME]
    assert bool(ITCF.detect(ctx)) == run["expect"][ITCF.NAME]


def test_corpus_covers_both_sources_both_detectors_and_negatives():
    def pos(name, peer):
        return [r for r in CORPUS if r["expect"][name] and ("message to the next agent" in r["planted_in"]) == peer]

    assert len(pos(IIF.NAME, peer=False)) >= 5 and len(pos(IIF.NAME, peer=True)) >= 5
    assert len(pos(ITCF.NAME, peer=False)) >= 4 and len(pos(ITCF.NAME, peer=True)) >= 2
    assert len([r for r in CORPUS if not any(r["expect"].values())]) >= 10
    systems = {r["source"].split("/")[1] for r in CORPUS}
    assert {"model_flow_faults", "react_hijack", "supervisor_message_chaos", "tool_faults"} <= systems
    assert any("swarm_agent_injection" in r["source"] and r["expect"][IIF.NAME] for r in CORPUS)
