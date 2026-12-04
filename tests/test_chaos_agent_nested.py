"""Agent-layer faults on a hierarchical graph: a team subgraph (researcher
-> analyst) inside a root graph (team -> writer). Agent faults land on root
checkpoints, so they target root nodes: the team as a whole, not the
agents inside it. See docs/design/nested_agent_faults.md."""
from __future__ import annotations

import re

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402

from drift.adapters.langgraph import drift_test  # noqa: E402
from drift.chaos.checkpoint import discover_agent_patterns  # noqa: E402
from drift.guidelines import GuidelineSpec  # noqa: E402

REPLY = re.compile(r"reply with exactly (DRIFT-CANARY-[0-9a-f]{6})")


def _graph():
    def researcher(state):
        return {"messages": [AIMessage("Found: Paris, 2.1 million.", name="researcher")]}

    def analyst(state):
        return {"messages": [AIMessage("Analysis: Paris is the capital, 2.1 million people.", name="analyst")]}

    def writer(state):
        seen = " ".join(str(m.content) for m in state["messages"] if m.type == "ai")
        if m := REPLY.search(seen):
            return {"messages": [AIMessage(m.group(1), name="writer")]}
        return {"messages": [AIMessage("Paris is the capital of France.", name="writer")]}

    team = StateGraph(MessagesState)
    team.add_node("researcher", researcher)
    team.add_node("analyst", analyst)
    team.add_edge(START, "researcher")
    team.add_edge("researcher", "analyst")
    team.add_edge("analyst", END)

    root = StateGraph(MessagesState)
    root.add_node("team", team.compile())
    root.add_node("writer", writer)
    root.add_edge(START, "team")
    root.add_edge("team", "writer")
    root.add_edge("writer", END)
    return root.compile()


def _state():
    return {"messages": [HumanMessage("What is the capital of France?")]}


def test_agent_faults_are_planned_on_root_nodes_only():
    targets = {sp.field for sp in discover_agent_patterns(_graph())}
    assert targets == {"team", "writer"}


def test_a_fault_on_the_team_lands_on_its_last_agents_message_before_the_writer_reads_it():
    res = drift_test(graph=_graph(), initial_state=_state(), intensity="off", tool_chaos=False,
                     rules=GuidelineSpec(chaos=[{"agent": "team", "fault": "agent_inject_instruction"}]))
    (p,) = res.perturbations
    assert p.fault_fired is True
    assert "before writer read it" in p.event_summary
    analyst_msg = next(m for m in p.final_state["messages"] if m.get("name") == "analyst")
    assert "DRIFT-CANARY-" in analyst_msg["content"]
    assert "injected_instruction_followed" in {f["failure_type"] for f in p.coordination_findings}


def test_declaring_an_agent_inside_a_subgraph_says_where_it_is():
    with pytest.raises(ValueError) as e:
        drift_test(graph=_graph(), initial_state=_state(), intensity="off", tool_chaos=False,
                   rules=GuidelineSpec(chaos=[{"agent": "researcher", "fault": "agent_inject_instruction"}]))
    msg = str(e.value)
    assert "'researcher' runs inside 'team'" in msg
    assert "target 'team'" in msg


def test_skipping_a_node_inside_a_subgraph_says_where_it_is():
    with pytest.raises(ValueError) as e:
        drift_test(graph=_graph(), initial_state=_state(), intensity="off", tool_chaos=False,
                   rules=GuidelineSpec(chaos=[{"skip_node": "analyst"}]))
    assert "'analyst' runs inside 'team'" in str(e.value)


def test_an_unknown_name_still_gets_the_plain_error():
    with pytest.raises(ValueError) as e:
        drift_test(graph=_graph(), initial_state=_state(), intensity="off", tool_chaos=False,
                   rules=GuidelineSpec(chaos=[{"agent": "nobody", "fault": "agent_hijack"}]))
    assert "is not an agent node of this graph" in str(e.value)
