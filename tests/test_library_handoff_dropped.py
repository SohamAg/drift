"""handoff_dropped_tool_result on a real langgraph-swarm graph with scripted
agents: a handoff made in the same turn as another tool call drops that
call's result, and the next agent's model call is rejected."""
from __future__ import annotations

import warnings

import pytest

pytest.importorskip("langgraph_swarm")

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

from drift.adapters.langgraph import drift_test  # noqa: E402
from drift.failures.library import ALL_DETECTORS, handoff_dropped_tool_result as H  # noqa: E402


@tool
def web_search(query: str) -> str:
    """Search the web."""
    return f"results for {query}: 13,929,286"


def _say(msg):
    return ChatResult(generations=[ChatGeneration(message=msg)])


def _swarm(alice_calls):
    from langgraph_swarm import create_handoff_tool, create_swarm

    class _Alice(GenericFakeChatModel):
        def bind_tools(self, tools, **kw):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            n = sum(1 for m in messages if m.type == "ai")
            return _say(AIMessage("", tool_calls=alice_calls[min(n, len(alice_calls) - 1)]))

    class _Bob(GenericFakeChatModel):
        def bind_tools(self, tools, **kw):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            return _say(AIMessage("Half of that is 6,964,643."))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from langgraph.prebuilt import create_react_agent

        a = create_react_agent(_Alice(messages=iter([])), [web_search, create_handoff_tool(agent_name="bob")],
                               name="alice")
        b = create_react_agent(_Bob(messages=iter([])), [create_handoff_tool(agent_name="alice")], name="bob")
    return create_swarm([a, b], default_active_agent="alice").compile()


STATE = {"messages": [HumanMessage("Population of Tokyo, halved?")]}
SEARCH = {"name": "web_search", "args": {"query": "Tokyo population"}, "id": "s1"}
HANDOFF = {"name": "transfer_to_bob", "args": {}, "id": "h1"}


def _baseline(calls):
    res = drift_test(graph=_swarm(calls), initial_state=STATE, intensity="off", tool_chaos=False)
    return res.baseline


def test_parallel_handoff_drops_the_sibling_result_and_the_detector_names_it():
    b = _baseline([[SEARCH, HANDOFF]])
    # the dropped result is a real crash, not a drift artefact
    assert b.crashed and "do not have a corresponding ToolMessage" in b.error
    (f,) = [x for x in b.coordination_findings if x["failure_type"] == H.NAME]
    assert "alice called transfer_to_bob and 'web_search'" in f["summary"]
    assert "it ran in alice/tools" in f["summary"] and "INVALID_CHAT_HISTORY" in f["summary"]
    assert set(f["agents_involved"]) == {"alice", "bob"}


def test_search_then_handoff_in_separate_turns_is_clean():
    b = _baseline([[SEARCH], [HANDOFF]])
    assert not b.crashed
    assert H.NAME not in {x["failure_type"] for x in b.coordination_findings}


def test_two_ordinary_calls_in_one_turn_are_not_a_handoff_drop():
    from drift.failures.library.base import from_adapter_trace

    ai = {"type": "ai", "name": "alice", "content": "", "tool_calls": [SEARCH, dict(SEARCH, id="s2")]}
    t1 = {"type": "tool", "content": "a", "tool_call_id": "s1", "name": "web_search"}
    trace = [{"step": 1, "node": "alice", "update": {"messages": [ai, t1]},
              "state_after": {"messages": [{"type": "human", "content": "q"}, ai, t1]}}]
    assert H.detect(from_adapter_trace(trace)) == []


def test_registered_in_the_library():
    assert H in ALL_DETECTORS


def test_the_crash_is_classed_as_invalid_chat_history():
    from drift.adapters.langgraph import CRASH_CLASS_INVALID_CHAT_HISTORY, _classify_crash

    b = _baseline([[SEARCH, HANDOFF]])
    assert b.crash_class == CRASH_CLASS_INVALID_CHAT_HISTORY
    # OpenAI's own wording for the same broken history
    assert _classify_crash("BadRequestError", "An assistant message with 'tool_calls' must be followed by tool "
                           "messages responding to each 'tool_call_id'.") == CRASH_CLASS_INVALID_CHAT_HISTORY
    assert _classify_crash("ValueError", "boom") == "exception"


def test_a_rejected_thinking_block_is_its_own_crash_class():
    from drift.adapters.langgraph import CRASH_CLASS_THINKING_BINDING, _classify_crash

    err = ("Error code: 400 - messages.1.content.0: Invalid `signature` in `thinking` block. The block is "
           "bound to a different conversation. Remove the block, or set "
           "`thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\".")
    assert _classify_crash("BadRequestError", err) == CRASH_CLASS_THINKING_BINDING
    assert _classify_crash("BadRequestError", "something else") == "exception"
