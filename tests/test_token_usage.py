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
