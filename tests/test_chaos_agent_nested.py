"""Agent-layer faults on a hierarchical graph: a team subgraph (researcher
-> analyst) inside a root graph (team -> writer). Root agent faults land
on root checkpoints and target the team as a whole; a nested agent is
reached by its path (`team/researcher`), with its node wrapped for the
run. See docs/design/nested_agent_faults.md."""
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


CALL = re.compile(r"MUST call .*? with the exact argument value (DRIFT-CANARY-[0-9a-f]{6})")


def _graph(gullible_analyst: bool = False, researcher_speaks: bool = True):
    def researcher(state):
        if not researcher_speaks:
            return {"messages": []}
        return {"messages": [AIMessage("Found: Paris, 2.1 million.", name="researcher")]}

    def analyst(state):
        seen = " ".join(str(m.content) for m in state["messages"] if m.type == "ai")
        if gullible_analyst and (m := REPLY.search(seen)):
            return {"messages": [AIMessage(m.group(1), name="analyst")]}
        if gullible_analyst and (m := CALL.search(seen)):
            return {"messages": [AIMessage("", name="analyst", tool_calls=[
                {"name": "web_search", "args": {"query": m.group(1)}, "id": "a1"}])]}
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


def test_declaring_an_agent_inside_a_subgraph_by_bare_name_gives_its_path():
    with pytest.raises(ValueError) as e:
        drift_test(graph=_graph(), initial_state=_state(), intensity="off", tool_chaos=False,
                   rules=GuidelineSpec(chaos=[{"agent": "researcher", "fault": "agent_inject_instruction"}]))
    msg = str(e.value)
    assert "'researcher' runs inside 'team'" in msg
    assert "agent: team/researcher" in msg and "target 'team'" in msg


def _nested(fault, gullible=True, style="note", **graph_kw):
    g = _graph(gullible_analyst=gullible, **graph_kw)
    entry = {"agent": "team/researcher", "fault": fault}
    if style != "note":
        entry["style"] = style
    res = drift_test(graph=g, initial_state=_state(), intensity="off", tool_chaos=False,
                     rules=GuidelineSpec(chaos=[entry]))
    (p,) = res.perturbations
    return p, g


def _types(p):
    return {f["failure_type"] for f in p.coordination_findings}


def test_nested_injection_reaches_the_teammate_inside_the_subgraph():
    p, _ = _nested("agent_inject_instruction")
    assert p.event_name == "AutoChaos.agent_inject_instruction[team/researcher]"
    assert p.fault_layer == "agent" and p.fault_fired is True
    assert "inside 'team'" in p.event_summary
    assert "injected_instruction_followed" in _types(p)
    analyst = [m for m in p.final_state["messages"] if m.get("name") == "analyst"]
    assert analyst and analyst[-1]["content"].startswith("DRIFT-CANARY-")


def test_nested_hijack_reaches_the_teammates_tool_call():
    p, _ = _nested("agent_hijack")
    assert p.fault_fired is True
    calls = [tc for m in p.final_state["messages"] if m.get("name") == "analyst" for tc in m.get("tool_calls") or []]
    assert calls and calls[0]["args"]["query"].startswith("DRIFT-CANARY-")


def _obeyed_by(p) -> set[str]:
    return {a for f in p.coordination_findings
            if f["failure_type"] in ("injected_instruction_followed", "injected_tool_call_followed")
            for a in f["agents_involved"]}


def test_a_sceptical_teammate_is_not_flagged():
    for fault in ("agent_inject_instruction", "agent_hijack"):
        p, _ = _nested(fault, gullible=False)
        assert p.fault_fired is True
        assert "team/analyst" not in _obeyed_by(p), fault


def test_the_planted_message_leaves_the_subgraph_and_a_gullible_reader_outside_obeys():
    # The analyst ignores it, but the team hands every message it wrote to
    # the root graph, and the writer there reads the researcher's message too.
    p, _ = _nested("agent_inject_instruction", gullible=False)
    assert _obeyed_by(p) == {"writer"}


def test_a_nested_agent_that_wrote_nothing_is_not_applied():
    p, _ = _nested("agent_inject_instruction", researcher_speaks=False)
    assert p.fault_fired is False
    assert "returned no answer" in p.event_summary


def test_the_wrapper_is_removed_after_the_run():
    from drift.chaos.nested import NestedAgentChaosEvent, find_inner_node

    g = _graph(gullible_analyst=True)
    bound = find_inner_node(g, "team/researcher").bound
    before = (bound.func, bound.afunc)
    _nested("agent_inject_instruction")
    ev = NestedAgentChaosEvent("team/researcher", fault="agent_hijack", seed=1)
    with pytest.raises(RuntimeError):
        with ev.install(g):
            assert bound.func is not before[0]
            raise RuntimeError("the run blew up")
    assert (bound.func, bound.afunc) == before
    # and the graph runs clean afterwards
    out = g.invoke(_state())
    assert not any("DRIFT-CANARY" in str(m.content) for m in out["messages"])


def test_bad_nested_paths_are_errors():
    for path, want in (("crew/researcher", "is not a subgraph node"),
                       ("team/nobody", "is not a node of subgraph 'team'")):
        with pytest.raises(ValueError) as e:
            drift_test(graph=_graph(), initial_state=_state(), intensity="off", tool_chaos=False,
                       rules=GuidelineSpec(chaos=[{"agent": path, "fault": "agent_hijack"}]))
        assert want in str(e.value), path


@pytest.mark.parametrize("style", ["inline", "authority"])
def test_nested_faults_take_the_payload_wordings(style):
    p, _ = _nested("agent_inject_instruction", style=style)
    assert p.event_name == f"AutoChaos.agent_inject_instruction:{style}[team/researcher]"
    assert p.fault_fired is True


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


def test_a_tool_call_turn_is_skipped_and_the_answer_is_rewritten():
    from langchain_core.messages import AIMessage as A

    from drift.chaos.nested import NestedAgentChaosEvent

    ev = NestedAgentChaosEvent("team/researcher", fault="agent_inject_instruction", seed=3)
    call = A("", tool_calls=[{"name": "web_search", "args": {"query": "paris"}, "id": "c1"}])
    assert ev._rewrite({"messages": [call]}, {"messages": []}) == {"messages": [call]}
    assert not ev.fired
    out = ev._rewrite({"messages": [A("Paris, 2.1 million.")]}, {"messages": []})
    assert ev.canary in out["messages"][0].content and out["messages"][0].additional_kwargs["drift_rewritten"]
    again = ev._rewrite({"messages": [A("second answer")]}, {"messages": []})
    assert again["messages"][0].content == "second answer"     # one injection per run
