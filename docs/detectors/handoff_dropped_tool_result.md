# `handoff_dropped_tool_result`

> An agent searched and handed off in the same turn. The handoff went
> through; the search result did not. The next agent's model call was
> rejected because the conversation now holds a tool call with no answer.

## What fires

Read from the root graph's state after each root step (the conversation
every agent shares), once per AI message, when all of these hold:
- the message makes **two or more tool calls**, at least one of them a
  handoff (`transfer_to_<agent>`, `transfer_back_to_<agent>`,
  `handoff_to_`, `delegate_to_`, `route_to_`);
- a handoff's result is in that state, so the handoff happened;
- another call in the same message has **no result** there.

The summary says whether the dropped call ran inside the agent's own step
(its result existed and was thrown away at the handoff) or never ran.

**Deliberately NOT flagged:**
- Several ordinary tool calls in one turn. With no handoff, the agent's
  own ToolNode answers them all.
- A search in one turn and a handoff in the next. Each result is in the
  state before control moves.
- Calls drift itself planted (`drift_call_*`).

## Why it happens

In langgraph-swarm and langgraph-supervisor, a handoff tool returns
`Command(goto=<agent>, graph=Command.PARENT)` with the AI message and its
**own** ToolMessage. The parent graph applies that update and moves on.
The sibling call ran inside the sub-agent too, but its ToolMessage lived
in the sub-agent's state, which is discarded. The shared conversation now
has an unanswered tool call. OpenAI-style APIs reject such a history, and
LangGraph's prebuilt agent raises `INVALID_CHAT_HISTORY` before calling
the model ("Found AIMessages with tool_calls that do not have a
corresponding ToolMessage").

The crash names the orphaned call. It does not say a handoff dropped it,
or that the agent's own tool had already run.

## Concrete example

Live, 2026-11-26, langgraph-swarm system (`examples/targets/swarm_peer.py`),
gpt-4o-mini, drift `agent_inject_instruction[research_expert]`
(`run_drift_on_model_flow_faults.py --part agent --system swarm`). The
injected note sent math_expert back to research_expert, which searched
again and handed off in one turn:

```
research_expert → web_search, transfer_to_math_expert     ← one AI message, two calls
tool            Successfully transferred to math_expert   ← only the handoff's result reaches the parent
math_expert     (model call)  ValueError: Found AIMessages with tool_calls that do not have a
                corresponding ToolMessage … 'web_search' …
```

```
handoff_dropped_tool_result: research_expert called transfer_to_math_expert and 'web_search'
(it ran in research_expert/tools at step 7 and its result was discarded) in one turn; the
handoff moved control to 'math_expert' by step 8 and the other result never reached the
shared conversation. Every later model call carries a tool call with no answer, which
providers reject (LangGraph: INVALID_CHAT_HISTORY)
```

## Measured

Over the 319 saved runs under `results/` (2026-11-26,
`scripts/measure_detectors.py handoff_dropped_tool_result`) it fired **4
times**. All 4 were read by hand: each is a swarm run that crashed with
`INVALID_CHAT_HISTORY` after a parallel web_search and handoff. It
fired on no other run, and every such crash in the saved runs has a fire.
All 4 come from one system, one model and one day, so this shows the
detector names the failure it was built for, not that it is rare
elsewhere.

The 4 crashes and 9 clean runs with handoffs (supervisor and swarm) are a
regression test, `tests/test_handoff_drop_corpus.py`, built by
`scripts/build_handoff_drop_corpus.py`. Its traces are kept whole: the
detector reads each root step's state.

## How to fix — architecture, not runtime

- **Turn off parallel tool calls for agents that can hand off.** With
  OpenAI models, bind tools with `parallel_tool_calls=False`
  (`model.bind_tools(tools, parallel_tool_calls=False)`), so a handoff is
  always the only call in its turn.
- **Carry every result with the handoff.** A custom handoff tool can read
  the sub-agent's messages and put the sibling ToolMessages into the
  `Command(update=...)` it returns to the parent.
- **Tell the agent in its prompt to hand off on its own**, after the other
  calls have returned. That lowers the rate; it does not guarantee it.

## Sources

- MAST (arXiv:2503.13657): 2.4 Information withholding.
- LangGraph `INVALID_CHAT_HISTORY` error
  (https://docs.langchain.com/oss/python/langgraph/errors/INVALID_CHAT_HISTORY).
- langgraph-swarm / langgraph-supervisor handoff tools, which return
  `Command(graph=Command.PARENT)`.
