"""drift_test(max_concurrency=N): rollouts run side by side, results are
the same as one at a time, runtime faults stay on their own rollout, and
the judge budget holds. docs/design/parallel_rollouts.md."""
from __future__ import annotations

import asyncio
import re

import pytest

from drift.adapters.langgraph import drift_test


class _InFlight:
    """An async graph that records how many of its runs overlap."""

    def __init__(self, delay: float = 0.02) -> None:
        self.now = 0
        self.peak = 0
        self.runs = 0
        self.delay = delay

    async def ainvoke(self, state: dict) -> dict:
        self.now += 1
        self.runs += 1
        self.peak = max(self.peak, self.now)
        try:
            await asyncio.sleep(self.delay)
            return {**state, "seen": dict(state)}
        finally:
            self.now -= 1


def _run(graph, **kw):
    return drift_test(graph=graph, initial_state={"flag": True, "items": ["x", "y"], "note": "hi"},
                      intensity="aggressive", seed=3, **kw)


def test_default_is_one_run_at_a_time():
    g = _InFlight()
    _run(g, perturbation_rollouts=3)
    assert g.peak == 1


def test_rollouts_of_a_perturbation_overlap_up_to_the_limit():
    g = _InFlight()
    res = _run(g, perturbation_rollouts=4, max_concurrency=3)
    assert g.peak == 3
    assert all(len(p.rollouts) == 3 for p in res.perturbations)


def test_noise_band_rollouts_overlap_too():
    g = _InFlight()
    res = _run(g, divergence_mode="tiered", baseline_rollouts=4, max_concurrency=4, max_perturbations=1)
    assert res.noise_band_source == "measured"
    assert g.peak == 4


def _shape(res):
    return [(p.event_name, p.outcome, p.outcome_counts, sorted(r.rollout_index for r in [p, *p.rollouts]),
             sorted(f["failure_type"] for f in p.coordination_findings)) for p in res.perturbations]


def test_results_match_the_sequential_run():
    seq = _run(_InFlight(0), perturbation_rollouts=3)
    par = _run(_InFlight(0), perturbation_rollouts=3, max_concurrency=3)
    assert _shape(seq) == _shape(par)
    assert [p.thread_id for p in seq.perturbations] == [p.thread_id for p in par.perturbations]


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2"])
def test_max_concurrency_must_be_a_positive_int(bad):
    with pytest.raises(ValueError, match="max_concurrency"):
        _run(_InFlight(0), max_concurrency=bad)


def test_the_judge_budget_is_not_overspent_by_concurrent_rollouts():
    class _Judge:
        def __init__(self):
            self.divergence_calls = 0

        async def judge(self, *, system: str, user: str) -> str:
            if '"equivalent"' in system or "semantically equivalent" in system:
                self.divergence_calls += 1
                await asyncio.sleep(0.01)      # let other rollouts reach the budget check
                return '{"equivalent": false, "reasoning": "different"}'
            return '{"failures": []}'

    judge = _Judge()
    res = drift_test(graph=_InFlight(0), initial_state={"flag": True, "items": ["x", "y"], "note": "hi"},
                     intensity="aggressive", seed=3, divergence_mode="tiered", judge_llm=judge,
                     max_judge_calls=2, perturbation_rollouts=4, max_concurrency=4)
    assert res.judge_calls_used <= 2
    assert judge.divergence_calls <= 2


# -- runtime faults: each rollout gets its own -----------------------------------------

langgraph = pytest.importorskip("langgraph")


def _tool_graph():
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    @tool
    def web_search(q: str) -> str:
        """Search the web."""
        return "Paris has 2.1 million people."

    async def agent(state):
        await asyncio.sleep(0.02)            # rollouts overlap here
        if not any(m.type == "tool" for m in state["messages"]):
            return {"messages": [AIMessage("", tool_calls=[{"name": "web_search", "args": {"q": "paris"},
                                                           "id": "c1"}])]}
        return {"messages": [AIMessage("done")]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode([web_search]))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", lambda s: "tools" if s["messages"][-1].tool_calls else END)
    g.add_edge("tools", "agent")
    return g.compile()


def test_each_concurrent_rollout_gets_the_tool_fault_once():
    from drift.guidelines import GuidelineSpec

    res = drift_test(graph=_tool_graph(), initial_state={"messages": [{"role": "user", "content": "Paris?"}]},
                     intensity="off", perturbation_rollouts=4, max_concurrency=4,
                     rules=GuidelineSpec(chaos=[{"tool": "web_search", "fault": "tool_inject_instruction"}]))
    (p,) = res.perturbations
    runs = [p, *p.rollouts]
    assert len(runs) == 4
    for r in runs:
        assert r.fault_fired is True, r.event_summary
        tool_msgs = [m for m in r.final_state["messages"] if m.get("type") == "tool" or m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert len(re.findall(r"DRIFT-CANARY-[0-9a-f]{6}", str(tool_msgs[0].get("content")))) == 1
