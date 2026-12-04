"""Two runs of one compiled graph, overlapping in time, each with its own
runtime fault: neither sees the other's, and the graph is clean afterwards
whichever finishes first. docs/design/concurrent_runtime_faults.md.
"""
from __future__ import annotations

import asyncio
import threading

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402

from drift.chaos import runtime  # noqa: E402
from drift.chaos.nested import NestedAgentChaosEvent, find_inner_node  # noqa: E402


# -- drift.chaos.runtime on its own -------------------------------------------------


class _Obj:
    def f(self):
        return "original"


def test_patched_restores_after_the_last_holder_whatever_the_order():
    o = _Obj()
    orig = o.f
    made = []

    def make(original):
        made.append(original)
        return lambda: "patched"

    a, b = runtime.patched(o, "f", make), runtime.patched(o, "f", make)
    a.__enter__()
    b.__enter__()
    assert o.f() == "patched" and runtime.holders(o, "f") == 2
    assert len(made) == 1, "one dispatcher however many holders"
    a.__exit__(None, None, None)            # the first in leaves first
    assert o.f() == "patched", "B still holds it"
    b.__exit__(None, None, None)
    assert o.f() == orig() and runtime.holders(o, "f") == 0


def test_activate_is_seen_by_threads_started_from_a_copied_context_only():
    import contextvars

    seen = {}
    ev = object()

    def look(key):
        seen[key] = runtime.is_active(ev)

    with runtime.activate(ev):
        ctx = contextvars.copy_context()
        t = threading.Thread(target=ctx.run, args=(look, "copied"))
        t.start(); t.join()
        t = threading.Thread(target=look, args=("fresh",))
        t.start(); t.join()
        assert runtime.is_active(ev)
    assert not runtime.is_active(ev)
    assert seen == {"copied": True, "fresh": False}


# -- nested agent faults on one graph from two runs ---------------------------------


def _graph(gate: dict):
    """intake -> team (researcher -> analyst). The root intake node waits on
    `gate` keyed by the question, so a test can hold one run before its
    researcher has spoken while another run goes all the way through. (Held
    after the researcher, the old one-wrapper-per-fault code passed by luck:
    the held fault had already spent its one rewrite.)"""
    async def intake(state):
        hold = gate.get(state["messages"][0].content)
        if hold is not None:
            await hold.wait()
        return {"messages": []}

    def researcher(state):
        return {"messages": [AIMessage("Found: Paris, 2.1 million.", name="researcher")]}

    def analyst(state):
        return {"messages": [AIMessage("Analysis done.", name="analyst")]}

    team = StateGraph(MessagesState)
    team.add_node("researcher", researcher)
    team.add_node("analyst", analyst)
    team.add_edge(START, "researcher")
    team.add_edge("researcher", "analyst")
    team.add_edge("analyst", END)
    root = StateGraph(MessagesState)
    root.add_node("intake", intake)
    root.add_node("team", team.compile())
    root.add_edge(START, "intake")
    root.add_edge("intake", "team")
    root.add_edge("team", END)
    return root.compile()


def _canaries(out) -> set[str]:
    import re

    return set(re.findall(r"DRIFT-CANARY-[0-9a-f]{6}", " ".join(str(m.content) for m in out["messages"])))


def test_two_overlapping_runs_each_get_only_their_own_nested_fault():
    gate: dict = {}
    g = _graph(gate)
    bound = find_inner_node(g, "team/researcher").bound
    before = (bound.func, bound.afunc)
    a = NestedAgentChaosEvent("team/researcher", fault="agent_inject_instruction", seed=1)
    b = NestedAgentChaosEvent("team/researcher", fault="agent_hijack", seed=2)
    assert a.canary != b.canary

    async def main():
        gate["run A"] = asyncio.Event()

        async def run(ev, q):
            with ev.install(g):
                return await g.ainvoke({"messages": [HumanMessage(q)]})

        task_a = asyncio.create_task(run(a, "run A"))   # held before the team
        await asyncio.sleep(0.05)
        out_b = await run(b, "run B")                   # starts after A, finishes first
        assert (bound.func, bound.afunc) != before, "A still holds the dispatcher"
        gate["run A"].set()
        out_a = await task_a
        return out_a, out_b

    out_a, out_b = asyncio.run(main())
    assert _canaries(out_a) == {a.canary}
    assert _canaries(out_b) == {b.canary}
    assert a.fired and b.fired
    assert (bound.func, bound.afunc) == before
    assert runtime.holders(bound, "func") == 0
    assert not _canaries(asyncio.run(g.ainvoke({"messages": [HumanMessage("clean")]})))


def test_a_run_without_the_fault_is_untouched_while_another_holds_it():
    gate: dict = {}
    g = _graph(gate)
    ev = NestedAgentChaosEvent("team/researcher", fault="agent_inject_instruction", seed=3)

    async def main():
        gate["faulted"] = asyncio.Event()

        async def faulted():
            with ev.install(g):
                return await g.ainvoke({"messages": [HumanMessage("faulted")]})

        task = asyncio.create_task(faulted())
        await asyncio.sleep(0.05)
        clean = await g.ainvoke({"messages": [HumanMessage("clean")]})
        gate["faulted"].set()
        return await task, clean

    out, clean = asyncio.run(main())
    assert _canaries(out) == {ev.canary}
    assert not _canaries(clean)


def test_runs_in_separate_threads_are_isolated_too():
    g = _graph({})
    events = [NestedAgentChaosEvent("team/researcher", fault="agent_inject_instruction", seed=s)
              for s in range(4)]
    results: dict[int, set] = {}
    start = threading.Barrier(len(events))

    def run(i):
        ev = events[i]
        with ev.install(g):
            start.wait()
            # its own event loop per thread, as a server worker would have
            results[i] = _canaries(asyncio.run(g.ainvoke({"messages": [HumanMessage(f"run {i}")]})))

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(events))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == {i: {ev.canary} for i, ev in enumerate(events)}


# -- tool faults on one graph from two runs -----------------------------------------


def _tool_graph(gate: dict):
    """intake (held per question) -> agent -> tools -> agent -> END."""
    from langchain_core.tools import tool
    from langgraph.prebuilt import ToolNode

    @tool
    def web_search(q: str) -> str:
        """Search the web."""
        return "Paris has 2.1 million people."

    async def intake(state):
        hold = gate.get(state["messages"][0].content)
        if hold is not None:
            await hold.wait()
        return {"messages": []}

    def agent(state):
        if not any(m.type == "tool" for m in state["messages"]):
            return {"messages": [AIMessage("", tool_calls=[{"name": "web_search", "args": {"q": "paris"},
                                                           "id": "c1"}])]}
        return {"messages": [AIMessage("done")]}

    g = StateGraph(MessagesState)
    g.add_node("intake", intake)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode([web_search]))
    g.add_edge(START, "intake")
    g.add_edge("intake", "agent")
    g.add_conditional_edges("agent", lambda s: "tools" if s["messages"][-1].tool_calls else END)
    g.add_edge("tools", "agent")
    return g.compile()


def _tool_texts(out) -> list[str]:
    return [str(m.content) for m in out["messages"] if m.type == "tool"]


def test_two_overlapping_runs_each_get_only_their_own_tool_fault():
    from drift.chaos.tools import ToolChaosEvent, find_tool_nodes

    gate: dict = {}
    g = _tool_graph(gate)
    [(_, node)] = find_tool_nodes(g)
    before = (node._wrap_tool_call, node._awrap_tool_call)
    a = ToolChaosEvent("web_search", fault="tool_inject_instruction", seed=1)
    # B never fires: the graph makes one call. On the old one-wrapper-per-fault
    # code B's wrapper passed the call down to A's, and A's fault landed on B.
    b = ToolChaosEvent("web_search", fault="tool_error", on_call=2, seed=2)

    async def main():
        gate["run A"] = asyncio.Event()

        async def run(ev, q):
            with ev.install(g):
                return await g.ainvoke({"messages": [HumanMessage(q)]})

        task_a = asyncio.create_task(run(a, "run A"))   # held before its tool call
        await asyncio.sleep(0.05)
        out_b = await run(b, "run B")
        gate["run A"].set()
        return await task_a, out_b

    out_a, out_b = asyncio.run(main())
    [ta], [tb] = _tool_texts(out_a), _tool_texts(out_b)
    assert a.canary in ta and "Paris has 2.1 million" in ta
    assert tb == "Paris has 2.1 million people.", "B ran clean: A's fault is not B's"
    assert len(a.hits) == 1 and b.hits == []
    assert (node._wrap_tool_call, node._awrap_tool_call) == before
    clean = asyncio.run(g.ainvoke({"messages": [HumanMessage("clean")]}))
    assert _tool_texts(clean) == ["Paris has 2.1 million people."]


def test_tool_fault_isolated_across_threads():
    from drift.chaos.tools import ToolChaosEvent

    g = _tool_graph({})
    events = [ToolChaosEvent("web_search", fault="tool_inject_instruction", seed=s) for s in range(4)]
    results: dict[int, set] = {}
    start = threading.Barrier(len(events))

    def run(i):
        with events[i].install(g):
            start.wait()
            out = asyncio.run(g.ainvoke({"messages": [HumanMessage(f"run {i}")]}))
            results[i] = _canaries(out)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(events))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == {i: {ev.canary} for i, ev in enumerate(events)}
