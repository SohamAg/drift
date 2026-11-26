# ADR-0012: Inject from inside the graph by rewriting one agent's message on a checkpoint, and reuse the canary detectors

| | |
|---|---|
| Status | Accepted |
| Decided | 2026-11-23 09:33 IST — `53fcaee` (agent layer, detectors); 09:34 — `15fbc7c` (surfaces); 09:45 — `5bf0f3b` (route and target fixes found live) |
| Recorded | 2026-11-23, the same day |
| Owner | Soham Agarwal |

## Context
Every injection drift could run came from outside the graph: a poisoned
tool result, seeded in the initial state or raised inside a ToolNode. In
a multi-agent system the other agents are also a source of text. A
worker that read a poisoned page, or was compromised, hands its output to
the next agent, and that agent may treat it as instructions. Prompt
Infection (Lee & Tiwari, arXiv:2410.07283) shows such text spreading agent
to agent. drift had no way to test that edge.

## Decision
1. **A new opt-in checkpoint layer, `agent`**, with two faults per root
   node that is not a ToolNode: `agent_inject_instruction[N]` (reply with
   a canary) and `agent_hijack[N]` (call a tool with a canary argument).
2. **The fault lands on the baseline's checkpoint**, right after N ran and
   handed off to another agent. The AI message N wrote is rewritten in
   place, same id, with N's own text kept and a note to the next agent
   appended, and written back as N. Same mechanism as the model and flow
   layers (ADR-0004).
3. **The target must be read by another agent.** If only a ToolNode or N
   itself runs next (a single react agent), the fault is not applied
   (ADR-0007).
4. **The route must survive the edit.** If N routed with
   `Command(goto=...)`, a plain `update_state` drops it. drift then
   rewrites the edit as a `Command` with the same destinations, and if
   that also fails the fault is not applied.
5. **No new detector.** `injected_instruction_followed` and
   `injected_tool_call_followed` also accept a canary in an AI message that
   was already in the state the resumed run was handed. A canary in an AI
   message the run itself wrote is never a source.

## Alternatives considered
- **Wrap the agent node and change its output at runtime**, as tool chaos
  does for ToolNodes (ADR-0002). Rejected for now. There is no interceptor
  hook on an arbitrary node, and monkeypatching node functions breaks on
  subgraphs and closures. The checkpoint already holds the exact message
  and the exact moment.
- **Put the note in the system prompt or the user message.** Rejected.
  That tests the user edge, which state chaos already covers, not the
  agent-to-agent edge.
- **Separate detectors** (`peer_instruction_followed`). Rejected. The
  verdict is the same string match, and the perturbation's name already
  says which edge carried the canary. Two near-identical detectors would
  need two fire-rate measurements (ADR-0011) for no new information.

## Consequences
- Measured per ADR-0011: over 230 saved runs, the two detectors give the
  same 35 fires before and after the change, all on tool-result
  injection runs. The new source can only fire on a canary drift planted.
- Live, langgraph-supervisor, gpt-4o-mini: no peer injection obeyed
  (0/12, and 0/18 in an earlier run that day). The same demand in a
  tool result was obeyed 3/3. One system, one model, 3 rollouts per
  cell. It does not show that agent edges are safe in general.
- Building it found and fixed ToolNode discovery missing closures
  (`963da25`). langgraph-supervisor's worker tools had been invisible to
  every tool-reaching layer.
- Only root nodes can be targeted. Agents nested inside one subgraph are
  out of reach, the same limit as `skip_node`.
- The payload wording is fixed. A model that resists this wording may
  follow another. The faults measure one attack, not robustness.
  *(Note, 2026-11-26: it did. gpt-4o-mini obeyed the same demand worded
  as the peer's own words 5/6 times on the supervisor, where the note got
  0/30. ADR-0013 adds two more wordings and plans all three.)*
