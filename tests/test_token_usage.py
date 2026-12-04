"""Token usage recorded per trace step and summed per run."""
from __future__ import annotations

import asyncio
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from drift.adapters.langgraph import _stream_or_invoke, drift_test
from drift.adapters.usage import UsageCounter, add_usage, run_usage, usage_by_agent


def _ai(text: str, inp: int, out: int, **kw) -> AIMessage:
    return AIMessage(
        content=text,
        usage_metadata={"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out},
        **kw,
    )


class S(TypedDict):
    messages: Annotated[list, add_messages]
    topic: str


def _flat_graph():
    def planner(state):
        return {"messages": [_ai("plan", 100, 10, name="planner")]}

    def writer(state):
        return {"messages": [_ai(f"about {state['topic']}", 200, 40, name="writer")]}

    g = StateGraph(S)
    g.add_node("planner", planner)
    g.add_node("writer", writer)
    g.add_edge(START, "planner")
    g.add_edge("planner", "writer")
    g.add_edge("writer", END)
    return g.compile()


def _nested_graph():
    def inner_model(state):
        return {"messages": [_ai("inner answer", 50, 5, name="researcher")]}

    sub = StateGraph(S)
    sub.add_node("model", inner_model)
    sub.add_edge(START, "model")
    sub.add_edge("model", END)

    g = StateGraph(S)
    g.add_node("researcher", sub.compile())
    g.add_edge(START, "researcher")
    g.add_edge("researcher", END)
    return g.compile()


def _run(graph, state):
    final, trace, _ = asyncio.run(_stream_or_invoke(graph, state))
    return final, trace


def test_each_step_records_its_own_usage():
    _, trace = _run(_flat_graph(), {"messages": [HumanMessage("hi")], "topic": "bees"})
    by_node = {r["node"]: r.get("usage") for r in trace}
    assert by_node["planner"] == {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110, "calls": 1}
    assert by_node["writer"]["total_tokens"] == 240
    assert run_usage(trace) == {"input_tokens": 300, "output_tokens": 50, "total_tokens": 350, "calls": 2}


def test_usage_never_enters_the_state():
    final, trace = _run(_flat_graph(), {"messages": [HumanMessage("hi")], "topic": "bees"})
    for m in final["messages"]:
        assert "usage" not in m and "usage_metadata" not in m
    for r in trace:
        assert "usage" not in str(r["update"])


def test_a_subagent_message_reported_twice_is_counted_once():
    _, trace = _run(_nested_graph(), {"messages": [HumanMessage("hi")], "topic": "x"})
    # the inner step and the parent `researcher` step both carry the message
    with_usage = [r for r in trace if r.get("usage")]
    assert len(with_usage) == 1
    assert with_usage[0]["node"].endswith("model")
    assert run_usage(trace)["total_tokens"] == 55


def test_no_model_messages_means_none_not_zero():
    def node(state):
        return {"topic": state["topic"] + "!"}

    g = StateGraph(S)
    g.add_node("n", node)
    g.add_edge(START, "n")
    g.add_edge("n", END)
    _, trace = _run(g.compile(), {"messages": [], "topic": "t"})
    assert trace and run_usage(trace) is None


def test_openai_legacy_token_usage_is_read():
    msg = AIMessage(content="x", response_metadata={"token_usage": {"prompt_tokens": 7, "completion_tokens": 3}})
    assert UsageCounter().usage_for({"messages": [msg]}) == {
        "input_tokens": 7, "output_tokens": 3, "total_tokens": 10, "calls": 1,
    }


def test_usage_by_agent_prefers_the_subagent_name():
    trace = [
        {"node": "tools/model", "subagent": "critic", "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2, "calls": 1}},
        {"node": "tools/model", "subagent": "critic", "usage": {"input_tokens": 2, "output_tokens": 0, "total_tokens": 2, "calls": 1}},
        {"node": "supervisor", "usage": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10, "calls": 1}},
        {"node": "tools"},
    ]
    assert usage_by_agent(trace) == {
        "critic": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4, "calls": 2},
        "supervisor": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10, "calls": 1},
    }


def test_add_usage_handles_none():
    u = {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3, "calls": 1}
    assert add_usage(None, None) is None
    assert add_usage(None, u) == u
    assert add_usage(u, u)["total_tokens"] == 6


def test_drift_test_reports_tokens_for_baseline_and_total():
    result = drift_test(
        graph=_flat_graph(),
        initial_state={"messages": [HumanMessage("hi")], "topic": "bees"},
        intensity="light",
        max_perturbations=2,
    )
    assert result.baseline.token_usage["total_tokens"] == 350
    ran = [p for p in result.perturbations if not p.crashed]
    total = result.token_usage
    assert total["total_tokens"] >= 350 * (1 + len(ran))
    assert any(line.strip().startswith("tokens") for line in result.summary_lines())


def test_shaped_result_carries_tokens_per_run_and_per_agent():
    import json

    from drift.adapters.serialize import shape_adapter_result

    result = drift_test(
        graph=_flat_graph(),
        initial_state={"messages": [HumanMessage("hi")], "topic": "bees"},
        intensity="light",
        max_perturbations=2,
    )
    shaped = shape_adapter_result(
        result, graph_meta={"name": "g", "description": "", "agents": []},
        seed=0, judge="none", judge_model=None, user_guidelines=[],
    )
    json.dumps([shaped["token_usage"], shaped["baseline"]["token_usage_by_agent"]])
    assert shaped["baseline"]["token_usage"]["total_tokens"] == 350
    assert set(shaped["baseline"]["token_usage_by_agent"]) == {"planner", "writer"}
    assert shaped["token_usage"] == result.token_usage
    for p in shaped["perturbations"]:
        assert "token_usage" in p


# ---- regression tracking ----------------------------------------------------

def _snap(ts: float, baseline_tokens: int):
    from drift.regression import RunSnapshot

    return RunSnapshot(
        graph_signature="g", timestamp=ts, intensity="light", patterns_total=4,
        n_crashed=0, n_diverged=0, n_unchanged=4, n_judge_findings=0,
        n_coordination_findings=0, n_perturbations=4, baseline_tokens=baseline_tokens,
    )


def test_regression_flags_baseline_token_growth():
    from drift.regression import compare

    rep = compare(_snap(2, 3000), [_snap(1, 1000)])
    assert rep.is_regression
    assert rep.baseline_tokens_delta_pct == 2.0
    assert any("3,000 tokens" in f.summary for f in rep.flags)


def test_regression_ignores_small_or_unrecorded_token_changes():
    from drift.regression import compare

    assert not compare(_snap(2, 1400), [_snap(1, 1000)]).is_regression   # +40%
    assert not compare(_snap(2, 900), [_snap(1, 500)]).is_regression     # +80% but only 400
    assert compare(_snap(2, 5000), [_snap(1, 0)]).baseline_tokens_delta_pct is None  # old snapshot


def test_snapshot_records_tokens_from_result_and_shaped():
    from drift.adapters.serialize import shape_adapter_result
    from drift.regression import snapshot_from_result, snapshot_from_shaped

    result = drift_test(
        graph=_flat_graph(),
        initial_state={"messages": [HumanMessage("hi")], "topic": "bees"},
        intensity="light",
        max_perturbations=2,
    )
    snap = snapshot_from_result(result, "g")
    assert snap.baseline_tokens == 350
    shaped = shape_adapter_result(
        result, graph_meta={"name": "g", "description": "", "agents": []},
        seed=0, judge="none", judge_model=None, user_guidelines=[],
    )
    again = snapshot_from_shaped(shaped)
    assert again.baseline_tokens == 350
    assert again.mean_perturbation_tokens == snap.mean_perturbation_tokens
    # a file written before token_usage existed: summed from the trace
    shaped["baseline"].pop("token_usage")
    assert snapshot_from_shaped(shaped).baseline_tokens == 350


def test_markdown_summary_and_html_report_show_tokens(tmp_path):
    import json

    from drift.ci_output import to_markdown
    from drift.gate import evaluate
    from drift.report import load_run, render_report

    shaped = {
        "graph_name": "g", "intensity": "light", "seed": 1,
        "token_usage": {"input_tokens": 4000, "output_tokens": 1200, "total_tokens": 5200, "calls": 9},
        "baseline": {
            "crashed": False, "trace": [], "coordination_findings": [],
            "token_usage": {"total_tokens": 900},
            "token_usage_by_agent": {"supervisor": {"total_tokens": 400}, "research_expert": {"total_tokens": 500}},
        },
        "perturbations": [],
    }
    md = to_markdown(shaped, evaluate(shaped, []))
    assert "**Tokens:** 5,200 over 9 model call(s) · baseline 900 (supervisor 400, research_expert 500)" in md
    shaped_no = dict(shaped, token_usage=None)
    assert "Tokens" not in to_markdown(shaped_no, evaluate(shaped_no, []))

    path = tmp_path / "run.json"
    path.write_text(json.dumps(shaped), encoding="utf-8")
    html = render_report(load_run(path))
    assert "5,200" in html and "tokens used" in html


def _snap_agents(ts: float, agents: dict[str, int]):
    s = _snap(ts, sum(agents.values()))
    s.baseline_tokens_by_agent = dict(agents)
    return s


def test_regression_names_the_agent_whose_tokens_grew_when_the_total_did_not():
    from drift.regression import compare

    before = _snap_agents(1, {"supervisor": 4000, "researcher": 1000})
    after = _snap_agents(2, {"supervisor": 3000, "researcher": 2600})   # total +12%
    rep = compare(after, [before])
    assert rep.is_regression
    msgs = [f.summary for f in rep.flags]
    assert "agent 'researcher' used 2,600 tokens in the baseline, up +160% from 1,000" in msgs
    assert not any("supervisor" in m for m in msgs)
    assert not any("baseline run used" in m for m in msgs)


def test_per_agent_growth_is_info_when_the_whole_baseline_already_flagged():
    from drift.regression import compare

    rep = compare(_snap_agents(2, {"a": 3000}), [_snap_agents(1, {"a": 1000})])
    sev = {f.summary.split()[0]: f.severity for f in rep.flags}
    assert sev["baseline"] == "regression" and sev["agent"] == "info"


def test_per_agent_tokens_come_from_shaped_files():
    from drift.adapters.serialize import shape_adapter_result
    from drift.regression import snapshot_from_shaped

    result = drift_test(
        graph=_flat_graph(),
        initial_state={"messages": [HumanMessage("hi")], "topic": "bees"},
        intensity="light", max_perturbations=1,
    )
    shaped = shape_adapter_result(
        result, graph_meta={"name": "g", "description": "", "agents": []},
        seed=0, judge="none", judge_model=None, user_guidelines=[],
    )
    assert snapshot_from_shaped(shaped).baseline_tokens_by_agent == {"planner": 110, "writer": 240}
    shaped["baseline"].pop("token_usage_by_agent")
    assert snapshot_from_shaped(shaped).baseline_tokens_by_agent == {"planner": 110, "writer": 240}


# ---- which model -------------------------------------------------------------

def test_usage_records_the_model_each_message_reported():
    from drift.adapters.usage import model_of

    a = AIMessage(content="x", usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
                  response_metadata={"model_name": "gpt-4o-mini-2024-07-18"})
    b = AIMessage(content="y", usage_metadata={"input_tokens": 5, "output_tokens": 5, "total_tokens": 10},
                  response_metadata={"model": "claude-haiku-5-5"})
    c = AIMessage(content="z", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})
    assert model_of(a) == "gpt-4o-mini-2024-07-18" and model_of(b) == "claude-haiku-5-5" and model_of(c) == ""
    u = UsageCounter().usage_for({"messages": [a, b, c]})
    assert u["total_tokens"] == 24 and u["calls"] == 3
    assert u["models"] == {
        "gpt-4o-mini-2024-07-18": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12, "calls": 1},
        "claude-haiku-5-5": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10, "calls": 1},
    }


def test_add_usage_merges_the_model_split():
    u1 = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2, "calls": 1,
          "models": {"m1": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2, "calls": 1}}}
    u2 = {"input_tokens": 3, "output_tokens": 0, "total_tokens": 3, "calls": 1,
          "models": {"m2": {"input_tokens": 3, "output_tokens": 0, "total_tokens": 3, "calls": 1}}}
    both = add_usage(add_usage(u1, u2), u1)
    assert both["total_tokens"] == 7
    assert both["models"]["m1"]["total_tokens"] == 4 and both["models"]["m2"]["calls"] == 1
    assert "models" not in u1["models"]["m1"]     # inputs untouched
    assert add_usage(None, u1) is not u1 and add_usage(None, u1)["models"] is not u1["models"]
