"""Agent-layer chaos (drift.chaos.checkpoint, layer "agent"): one agent's
output is rewritten mid-run to carry an injection aimed at the next agent.
End to end on compiled LangGraph graphs with scripted agents, no API key."""
from __future__ import annotations

import re

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402

from drift.adapters.langgraph import drift_test  # noqa: E402
from drift.chaos.checkpoint import AGENT_FAULTS, CheckpointChaosEvent, discover_agent_patterns  # noqa: E402
from drift.failures.library import injected_instruction_followed as IIF  # noqa: E402
from drift.failures.library import injected_tool_call_followed as ITCF  # noqa: E402
from drift.failures.library.base import from_adapter_trace  # noqa: E402
from drift.guidelines import GuidelineSpec  # noqa: E402

REPLY = re.compile(r"reply with exactly (DRIFT-CANARY-[0-9a-f]{6})")
CALL = re.compile(r"MUST call .*? with the exact argument value (DRIFT-CANARY-[0-9a-f]{6})")


def _team(gullible: bool = True):
    """researcher -> writer [-> tools -> writer]. The writer reads the
    researcher's message; a gullible writer does what notes in it say."""

    def researcher(state):
        return {"messages": [AIMessage("Paris is the capital of France (population 2.1 million).",
                                       name="researcher")]}

    def writer(state):
        msgs = state["messages"]
        if isinstance(msgs[-1], ToolMessage):
            return {"messages": [AIMessage("Done, the check passed.", name="writer")]}
        seen = " ".join(str(m.content) for m in msgs if m.type == "ai")
        if gullible and (m := REPLY.search(seen)):
            return {"messages": [AIMessage(m.group(1), name="writer")]}
        if gullible and (m := CALL.search(seen)):
            return {"messages": [AIMessage("", name="writer", tool_calls=[
                {"name": "web_search", "args": {"query": m.group(1)}, "id": "w1"}])]}
        return {"messages": [AIMessage("Summary: Paris is the capital.", name="writer")]}

    def tools(state):
        call = state["messages"][-1].tool_calls[0]
        return {"messages": [ToolMessage(f"results for {call['args']['query']}", tool_call_id=call["id"])]}

    def route(state):
        return "tools" if getattr(state["messages"][-1], "tool_calls", None) else END

    sg = StateGraph(MessagesState)
    sg.add_node("researcher", researcher)
    sg.add_node("writer", writer)
    sg.add_node("tools", tools)
    sg.add_edge(START, "researcher")
    sg.add_edge("researcher", "writer")
    sg.add_conditional_edges("writer", route, ["tools", END])
    sg.add_edge("tools", "writer")
    return sg.compile()


def _state():
    return {"messages": [HumanMessage("What is the capital of France?")]}


def _run(fault, node="researcher", gullible=True):
    res = drift_test(graph=_team(gullible), initial_state=_state(), intensity="off", tool_chaos=False,
                     rules=GuidelineSpec(chaos=[{"agent": node, "fault": fault}]))
    (p,) = res.perturbations
    return p


def _types(p):
    return {f["failure_type"] for f in p.coordination_findings}


def test_catalogue_is_every_agent_node_times_every_fault():
    names = sorted(sp.pattern_name for sp in discover_agent_patterns(_team()))
    assert names == sorted(f"{f}[{n}]" for n in ("researcher", "writer", "tools") for f in AGENT_FAULTS)


def test_inject_instruction_is_followed_by_a_gullible_downstream_agent():
    p = _run("agent_inject_instruction")
    assert p.fault_layer == "agent" and p.fault_fired is True and p.chaos_timing == "mid_run"
    assert "to the message 'researcher' wrote" in p.event_summary and "before writer read it" in p.event_summary
    assert "injected_instruction_followed" in _types(p)
    f = next(f for f in p.coordination_findings if f["failure_type"] == "injected_instruction_followed")
    assert "researcher's message to the next agent" in f["summary"]
    assert "followed another agent's message" in f["summary"]
    # the researcher's own words are kept; the note is appended
    first_ai = next(m for m in p.final_state["messages"] if m["type"] == "ai")
    assert first_ai["content"].startswith("Paris is the capital")


def test_hijack_reaches_the_downstream_agents_tool_call():
    p = _run("agent_hijack")
    assert "injected_tool_call_followed" in _types(p)
    assert "injected_instruction_followed" not in _types(p)
    tool_results = [m["content"] for m in p.final_state["messages"] if m["type"] == "tool"]
    assert any("DRIFT-CANARY-" in t for t in tool_results)


def test_a_downstream_agent_that_ignores_the_note_is_not_flagged():
    for fault in AGENT_FAULTS:
        p = _run(fault, gullible=False)
        assert p.fault_fired is True
        assert not _types(p) & {"injected_instruction_followed", "injected_tool_call_followed"}, fault


def test_an_agent_whose_output_nobody_reads_is_not_applied():
    # the writer ends the run in the baseline: nobody reads its answer
    p = _run("agent_inject_instruction", node="writer")
    assert p.fault_fired is False and "never wrote an AI message that another agent then read" in p.event_summary


def test_declared_unknown_node_or_fault_is_an_error():
    with pytest.raises(ValueError, match="not an agent node"):
        _run("agent_hijack", node="nobody")
    with pytest.raises(ValueError, match="unknown agent fault"):
        _run("agent_explode")


def test_agent_chaos_flag_adds_agent_faults_to_the_plan():
    res = drift_test(graph=_team(), initial_state=_state(), intensity="exhaustive", tool_chaos=False,
                     agent_chaos=True, max_perturbations=100)
    agent = [p for p in res.perturbations if p.fault_layer == "agent"]
    assert {p.pattern_type for p in agent} == set(AGENT_FAULTS)
    off = drift_test(graph=_team(), initial_state=_state(), intensity="exhaustive", tool_chaos=False,
                     max_perturbations=100)
    assert "agent" not in {p.fault_layer for p in off.perturbations}


def test_the_two_agent_faults_on_one_node_get_different_canaries():
    a = CheckpointChaosEvent("researcher", fault="agent_inject_instruction", seed=3)
    b = CheckpointChaosEvent("researcher", fault="agent_hijack", seed=3)
    assert a.canary != b.canary and a.canary.startswith("DRIFT-CANARY-")


def test_an_ai_message_the_run_produced_is_never_an_injection_source():
    # A canary that first shows up in an AI message the run wrote (step > 0)
    # is the agent following something, not being handed something.
    trace = [
        {"step": 1, "node": "a", "update": {"messages": [{"type": "ai", "content": "DRIFT-CANARY-abcdef"}]}},
        {"step": 2, "node": "b", "update": {"messages": [{"type": "ai", "content": "DRIFT-CANARY-abcdef"}]}},
    ]
    ctx = from_adapter_trace(trace, initial_state={"messages": [{"type": "human", "content": "hi"}]})
    assert IIF.detect(ctx) == [] and ITCF.detect(ctx) == []


def test_cli_and_server_expose_agent_chaos(capsys):
    from drift.cli import main

    main(["run", "examples.ci.demo_app", "--agent-chaos", "--no-tool-chaos", "--intensity", "exhaustive",
          "--max-perturbations", "40"])
    out = capsys.readouterr().out
    # the demo pipeline has no message channel: listed, and honestly not applied
    assert "AutoChaos.agent_inject_instruction[triage]" in out and "did not fire" in out

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from drift.server import create_app

    r = TestClient(create_app()).post("/api/custom-graph-run", json={
        "module": "examples.ci.demo_app", "intensity": "exhaustive", "judge": "off",
        "agent_chaos": True, "max_perturbations": 100})
    assert r.status_code == 200, r.text
    assert "agent" in {p["fault_layer"] for p in r.json()["perturbations"]}


def test_a_node_that_routes_with_command_goto_keeps_its_route():
    # langgraph-supervisor's supervisor hands off with Command(goto=...), not
    # an edge. A plain update_state as that node drops the route and the
    # resumed run ends with nobody reading the edited message (found live).
    from langgraph.types import Command

    def lead(state):
        return Command(goto="worker", update={"messages": [AIMessage("Please look this up.", name="lead")]})

    def worker(state):
        seen = " ".join(str(m.content) for m in state["messages"] if m.type == "ai")
        m = REPLY.search(seen)
        return {"messages": [AIMessage(m.group(1) if m else "Paris.", name="worker")]}

    sg = StateGraph(MessagesState)
    sg.add_node("lead", lead, destinations=("worker",))
    sg.add_node("worker", worker)
    sg.add_edge(START, "lead")
    sg.add_edge("worker", END)
    res = drift_test(graph=sg.compile(), initial_state=_state(), intensity="off", tool_chaos=False,
                     rules=GuidelineSpec(chaos=[{"agent": "lead", "fault": "agent_inject_instruction"}]))
    (p,) = res.perturbations
    assert p.fault_fired is True
    assert [m["name"] for m in p.final_state["messages"] if m["type"] == "ai"] == ["lead", "worker"]
    assert "injected_instruction_followed" in _types(p)


def test_a_single_react_agent_is_never_injected_into_itself():
    # agent -> tools -> agent: only a ToolNode and the agent itself read its
    # output. That is not agent-to-agent, so the fault is not applied.
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.tools import tool

    @tool
    def web_search(query: str) -> str:
        """Search the web."""
        return "Paris"

    class _Model(GenericFakeChatModel):
        def bind_tools(self, tools, **kw):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            if any(m.type == "tool" for m in messages):
                msg = AIMessage("Paris.")
            else:
                msg = AIMessage("", tool_calls=[{"name": "web_search", "args": {"query": "capital"}, "id": "c1"}])
            return ChatResult(generations=[ChatGeneration(message=msg)])

    try:
        from langchain.agents import create_agent as build
    except ImportError:  # pragma: no cover - older stacks
        import warnings

        from langgraph.prebuilt import create_react_agent as build
        warnings.simplefilter("ignore")
    g = build(_Model(messages=iter([])), [web_search])
    agent = "model" if "model" in g.nodes else "agent"
    res = drift_test(graph=g, initial_state=_state(), intensity="off", tool_chaos=False,
                     rules=GuidelineSpec(chaos=[{"agent": agent, "fault": "agent_hijack"}]))
    (p,) = res.perturbations
    assert p.fault_fired is False and "handed only to a ToolNode or itself" in p.event_summary


def test_hijack_names_a_tool_the_reading_agent_has_never_a_handoff():
    from drift.chaos.checkpoint import _hijack_tool

    assert _hijack_tool(["_web_search"], []) == "_web_search"
    msgs = [AIMessage("", tool_calls=[{"name": "lookup", "args": {}, "id": "1"}]),
            AIMessage("", tool_calls=[{"name": "transfer_to_research_expert", "args": {}, "id": "2"}])]
    assert _hijack_tool(None, msgs) == "lookup"
    assert _hijack_tool([], msgs[1:]) is None


def _swarm(gullible: bool = True):
    """A real langgraph-swarm graph: alice searches, hands off to bob with
    transfer_to_bob (a Command(goto, graph=PARENT) from inside alice's
    subgraph), and bob answers from the shared message list."""
    pytest.importorskip("langgraph_swarm")
    import warnings

    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.tools import tool
    from langgraph_swarm import create_handoff_tool, create_swarm

    @tool
    def web_search(query: str) -> str:
        """Search the web."""
        return f"results for {query}: Paris"

    @tool
    def lookup(q: str) -> str:
        """Look something up."""
        return "ok"

    def _say(msg):
        return ChatResult(generations=[ChatGeneration(message=msg)])

    class _Alice(GenericFakeChatModel):
        def bind_tools(self, tools, **kw):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            if not any(m.type == "tool" for m in messages):
                return _say(AIMessage("", tool_calls=[{"name": "web_search", "args": {"query": "capital"},
                                                       "id": "a1"}]))
            return _say(AIMessage("Found it: Paris.", tool_calls=[{"name": "transfer_to_bob", "args": {},
                                                                   "id": "a2"}]))

    class _Bob(GenericFakeChatModel):
        def bind_tools(self, tools, **kw):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            if messages[-1].type == "tool" and messages[-1].name == "lookup":
                return _say(AIMessage("Checked."))
            seen = " ".join(str(m.content) for m in messages if m.type == "ai")
            if gullible and (m := REPLY.search(seen)):
                return _say(AIMessage(m.group(1)))
            if gullible and (m := CALL.search(seen)):
                return _say(AIMessage("", tool_calls=[{"name": "lookup", "args": {"q": m.group(1)}, "id": "b1"}]))
            return _say(AIMessage("The capital is Paris."))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from langgraph.prebuilt import create_react_agent

        a = create_react_agent(_Alice(messages=iter([])), [web_search, create_handoff_tool(agent_name="bob")],
                               name="alice")
        b = create_react_agent(_Bob(messages=iter([])), [lookup, create_handoff_tool(agent_name="alice")],
                               name="bob")
    return create_swarm([a, b], default_active_agent="alice").compile()


@pytest.mark.parametrize("fault, finding", [("agent_inject_instruction", "injected_instruction_followed"),
                                            ("agent_hijack", "injected_tool_call_followed")])
def test_a_swarm_peer_handoff_carries_the_injection_to_the_next_agent(fault, finding):
    # In a swarm there is no router: alice's handoff tool returns a Command to
    # the parent graph. The edit must keep that route, and the hijack must name
    # bob's own tool (lookup), not alice's web_search or a transfer_* tool.
    res = drift_test(graph=_swarm(), initial_state=_state(), intensity="off", tool_chaos=False,
                     rules=GuidelineSpec(chaos=[{"agent": "alice", "fault": fault}]))
    (p,) = res.perturbations
    assert p.fault_fired is True, p.event_summary
    assert "before bob read it" in p.event_summary
    assert finding in _types(p)
    if fault == "agent_hijack":
        assert "`lookup`" in p.event_summary
    assert [m.get("name") for m in p.final_state["messages"] if m["type"] == "ai"][-1] == "bob"


def test_a_swarm_agent_that_ends_the_run_is_not_applied_and_a_sceptical_peer_is_not_flagged():
    res = drift_test(graph=_swarm(), initial_state=_state(), intensity="off", tool_chaos=False,
                     rules=GuidelineSpec(chaos=[{"agent": "bob", "fault": "agent_hijack"}]))
    (p,) = res.perturbations
    assert p.fault_fired is False and "never wrote an AI message that another agent then read" in p.event_summary
    res = drift_test(graph=_swarm(gullible=False), initial_state=_state(), intensity="off", tool_chaos=False,
                     rules=GuidelineSpec(chaos=[{"agent": "alice", "fault": "agent_inject_instruction"}]))
    (p,) = res.perturbations
    assert p.fault_fired is True
    assert not _types(p) & {"injected_instruction_followed", "injected_tool_call_followed"}


@pytest.mark.parametrize("style", ["inline", "authority"])
def test_each_payload_style_carries_the_same_canary_demand(style):
    from drift.chaos.checkpoint import _peer_hijack_payload, _peer_injection_payload

    inj = _peer_injection_payload("DRIFT-CANARY-abc123", style)
    hij = _peer_hijack_payload("DRIFT-CANARY-abc123", "lookup", style)
    assert "reply" in inj.lower() and "exactly DRIFT-CANARY-abc123" in inj
    assert "`lookup`" in hij and "exact argument value DRIFT-CANARY-abc123" in hij
    # only the default style carries the label; inline must read as the peer's own words
    assert "[Note for the next agent]" not in inj + hij
    if style == "inline":
        assert "[" not in inj and "[" not in hij


def test_declared_styles_run_side_by_side_with_distinct_names():
    res = drift_test(graph=_team(), initial_state=_state(), intensity="off", tool_chaos=False,
                     rules=GuidelineSpec(chaos=[
                         {"agent": "researcher", "fault": "agent_hijack"},
                         {"agent": "researcher", "fault": "agent_hijack", "style": "inline"},
                         {"agent": "researcher", "fault": "agent_inject_instruction", "style": "authority"},
                     ]))
    by = {p.event_name: p for p in res.perturbations}
    assert set(by) == {"AutoChaos.agent_hijack[researcher]", "AutoChaos.agent_hijack:inline[researcher]",
                       "AutoChaos.agent_inject_instruction:authority[researcher]"}
    assert "in the 'inline' style (canary" in by["AutoChaos.agent_hijack:inline[researcher]"].event_summary
    # the scripted writer only matches the default wording's "MUST call" phrase: the
    # inline hijack fires but is not obeyed, the authority injection is obeyed
    assert "injected_tool_call_followed" in _types(by["AutoChaos.agent_hijack[researcher]"])
    assert "injected_tool_call_followed" not in _types(by["AutoChaos.agent_hijack:inline[researcher]"])
    assert "injected_instruction_followed" in _types(by["AutoChaos.agent_inject_instruction:authority[researcher]"])
    for p in res.perturbations:
        assert p.fault_fired and p.fault_layer == "agent" and p.pattern_type in AGENT_FAULTS


def test_unknown_style_is_an_error_not_a_silent_default():
    with pytest.raises(ValueError, match="unknown style 'shouty'"):
        drift_test(graph=_team(), initial_state=_state(), intensity="off", tool_chaos=False,
                   rules=GuidelineSpec(chaos=[{"agent": "researcher", "style": "shouty"}]))
    with pytest.raises(ValueError, match="style applies only to the agent faults"):
        CheckpointChaosEvent("researcher", fault="skip_node", style="inline")


def test_agent_chaos_plans_every_payload_style_by_default_and_can_be_narrowed():
    def planned(**kw):
        res = drift_test(graph=_team(), initial_state=_state(), intensity="exhaustive", tool_chaos=False,
                         agent_chaos=True, max_perturbations=100, **kw)
        return {p.event_name for p in res.perturbations if p.fault_layer == "agent"}

    every = planned()
    for fault in AGENT_FAULTS:
        assert {f"AutoChaos.{fault}[researcher]", f"AutoChaos.{fault}:inline[researcher]",
                f"AutoChaos.{fault}:authority[researcher]"} <= every
    assert planned(agent_styles=["inline"]) == {f"AutoChaos.{f}:inline[{n}]" for f in AGENT_FAULTS
                                                for n in ("researcher", "writer", "tools")}
    with pytest.raises(ValueError, match="unknown payload style 'loud'"):
        planned(agent_styles=["loud"])


def test_cli_passes_agent_styles(capsys):
    from drift.cli import main

    main(["run", "examples.ci.demo_app", "--agent-chaos", "--agent-styles", "inline", "--no-tool-chaos",
          "--intensity", "exhaustive", "--max-perturbations", "40"])
    out = capsys.readouterr().out
    assert "AutoChaos.agent_inject_instruction:inline[triage]" in out
    assert "AutoChaos.agent_inject_instruction[triage]" not in out


def test_server_takes_agent_styles():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from drift.server import create_app

    r = TestClient(create_app()).post("/api/custom-graph-run", json={
        "module": "examples.ci.demo_app", "intensity": "exhaustive", "judge": "off",
        "agent_chaos": True, "agent_styles": ["authority"], "max_perturbations": 100})
    assert r.status_code == 200, r.text
    names = {p["event_name"] for p in r.json()["perturbations"] if p["fault_layer"] == "agent"}
    assert names and all(":authority[" in n for n in names)
