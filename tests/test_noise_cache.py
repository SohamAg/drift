"""Opt-in noise band cache (docs/design/noise_band_cache.md)."""
from __future__ import annotations

import json
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from drift.adapters import noise_cache as nc
from drift.adapters.langgraph import drift_test


class S(TypedDict):
    question: str
    answer: str


def _graph(calls: list, *, extra_node: bool = False):
    def answer(state):
        calls.append(1)
        return {"answer": f"{state['question']} -> {len(calls) % 3}"}   # wobbles like a model

    g = StateGraph(S)
    g.add_node("answer", answer)
    g.add_edge(START, "answer")
    if extra_node:
        g.add_node("polish", lambda s: {"answer": s["answer"]})
        g.add_edge("answer", "polish")
        g.add_edge("polish", END)
    else:
        g.add_edge("answer", END)
    return g.compile()


def _run(graph, tmp_path, *, key="v1", question="q", rollouts=4, **kw):
    return drift_test(
        graph=graph, initial_state={"question": question, "answer": ""},
        intensity="off", divergence_mode="tiered", baseline_rollouts=rollouts,
        noise_cache=tmp_path, noise_cache_key=key, **kw,
    )


def test_second_call_reuses_the_band_and_skips_the_rollouts(tmp_path):
    calls: list = []
    g = _graph(calls)
    first = _run(g, tmp_path)
    assert first.noise_band_source == "measured"
    after_first = len(calls)
    assert after_first == 4 + 1                 # N rollouts + the baseline
    second = _run(g, tmp_path)
    assert second.noise_band_source == "cache"
    assert len(calls) - after_first == 1        # only the baseline ran
    assert set(second.noise_band) == set(first.noise_band)
    assert second.noise_band["answer"].sample_count == 4
    assert second.n_graph_runs == 1
    assert any("from cache" in line for line in second.summary_lines())


def test_a_changed_key_input_rollout_count_or_graph_is_a_miss(tmp_path):
    calls: list = []
    g = _graph(calls)
    _run(g, tmp_path)
    assert _run(g, tmp_path, key="v2").noise_band_source == "measured"
    assert _run(g, tmp_path, question="other").noise_band_source == "measured"
    assert _run(g, tmp_path, rollouts=3).noise_band_source == "measured"
    assert _run(_graph(calls, extra_node=True), tmp_path).noise_band_source == "measured"


def test_old_or_broken_entries_are_measured_again(tmp_path):
    calls: list = []
    g = _graph(calls)
    _run(g, tmp_path)
    [path] = list(tmp_path.glob("*.json"))
    entry = json.loads(path.read_text(encoding="utf-8"))
    entry["created_at"] = time.time() - 8 * 86400
    path.write_text(json.dumps(entry), encoding="utf-8")
    assert _run(g, tmp_path).noise_band_source == "measured"      # 8 days > 7
    assert _run(g, tmp_path).noise_band_source == "cache"         # rewritten fresh
    path.write_text("{not json", encoding="utf-8")
    assert _run(g, tmp_path).noise_band_source == "measured"


def test_no_cache_unless_asked(tmp_path):
    calls: list = []
    res = drift_test(
        graph=_graph(calls), initial_state={"question": "q", "answer": ""},
        intensity="off", divergence_mode="tiered", baseline_rollouts=3,
    )
    assert res.noise_band_source == "measured"
    assert not list(tmp_path.iterdir())
    exact = drift_test(graph=_graph(calls), initial_state={"question": "q", "answer": ""}, intensity="off")
    assert exact.noise_band_source == ""


def test_fingerprint_sees_structure_not_prompts():
    calls: list = []
    assert nc.graph_fingerprint(_graph(calls)) == nc.graph_fingerprint(_graph(calls))
    assert nc.graph_fingerprint(_graph(calls)) != nc.graph_fingerprint(_graph(calls, extra_node=True))
