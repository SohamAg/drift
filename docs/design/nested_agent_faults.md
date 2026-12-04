# Design: agent faults on agents inside a subgraph

Status: option B shipped 2026-12-04 for agents declared by path
(`agent: team/researcher`); not planned automatically. Author: Claude
Code working under Soham's direction.

## Where things stand

Agent-layer faults (ADR-0012) rewrite one agent's message on a **root**
checkpoint of the baseline run and resume from there. That reaches every
agent that is a root node: a supervisor's workers, a swarm's peers.

It does not reach an agent inside a subgraph. In a hierarchical system,

    root:  team ──▶ writer
    team:  researcher ──▶ analyst

the whole `team` subgraph runs inside one root step. The root checkpoints
are "before team" and "after team"; there is no root checkpoint between
the researcher and the analyst, so the researcher → analyst edge cannot
be poisoned. What drift can do today (pinned by
`tests/test_chaos_agent_nested.py`):

- agent faults are planned on `team` and `writer`;
- a fault on `team` rewrites the team's last message (the analyst's)
  before the writer reads it: the team → writer edge is covered;
- declaring `{agent: researcher}` fails with "'researcher' runs inside
  'team', a subgraph … target 'team'".

Hierarchical teams are common: LangGraph's own hierarchical-teams
tutorial, `create_supervisor` nested inside a supervisor, and
deepagents' sub-agents, which run inside a tool call one level further
down. The inner edges are where a planted instruction travels furthest
without a human-visible message.

## Options

### A. Subgraph checkpoints

Compile the subgraph with its own checkpointer namespace, interrupt
before the analyst, rewrite the researcher's message with
`update_state(config with checkpoint_ns)`, resume.

- Needs drift to recompile the user's subgraph with `interrupt_before`,
  or the user to compile it that way. drift does not own the build.
- Resuming a nested interrupt resumes the parent step too; the parent's
  writes after the subgraph are then replayed by LangGraph, which is the
  behaviour we want, but it leans on more of LangGraph's nested
  checkpoint API (`checkpoint_ns`, `subgraphs=True` in `get_state`) than
  drift uses anywhere else.
- Does not reach sub-agents run inside a tool call (deepagents): those
  are not subgraph nodes at all.

### B. Wrap the inner agent's node at run time (recommended)

The tool layer already works this way (ADR-0002): drift wraps a
ToolNode's call for the duration of one run and restores it after.
Do the same for a node inside a subgraph: wrap
`subgraph.nodes["researcher"]`'s runnable so that, on the run carrying
the fault, the AI message it returns gets the payload appended (the same
`_peer_injection_payload` / `_peer_hijack_payload`, the same canary).

- Works at any depth, and for any subgraph reachable through
  `get_subgraphs(recurse=True)`; no checkpointer needed.
- The verdict is unchanged: the canary detectors read the trace, and
  `subgraphs=True` streaming already shows the analyst's step.
- `fault_fired` is "the wrapped node returned an AI message on this run",
  so an agent the run never reached is reported not applied (ADR-0007).
- Risk: the wrapper mutates a compiled graph object. It must be undone
  in a `finally`, and two concurrent runs of the same graph object must
  not see each other's wrapper. drift runs perturbations sequentially
  today; the wrapper should key on a context variable set per run, the
  way tool interceptors key on the active event, so a later move to
  parallel runs does not break it. (Done 2026-12-04, for tool faults as
  well, which did not key on anything either; see
  [concurrent_runtime_faults.md](concurrent_runtime_faults.md).)
- Still does not reach deepagents' tool-dispatched sub-agents; those
  need the tool layer (a hijacked tool result already covers the
  sub-agent's input side).

### C. Rewrite the message in the stream

drift consumes the stream; it could edit the researcher's message as it
passes. It cannot: the stream is a copy of what the graph wrote, and
changing drift's copy changes nothing the analyst reads.

## Proposal (built the same day)

Shipped as `drift.chaos.nested`. One thing the proposal missed: the
injection detectors took an AI message as a planted source only at step
0, where a root fault's rewrite sits. A nested rewrite is produced by the
run itself, so the wrapper marks it (`additional_kwargs.drift_rewritten`),
normalisation keeps the mark, and `injection_sources` reads it. The
done-when list below is met by `tests/test_chaos_agent_nested.py`, and
item 5 by a live run the same day on langgraph-supervisor's multi-level
example (see `docs/checkpoint_chaos.md`): the nested inline reply demand
landed 3/3, and reading its fires found three detector false positives
on hierarchies, fixed before the numbers were taken.

Build B behind the existing names. `agent_inject_instruction[team/researcher]`
(path syntax, as tool nodes already use `research_expert/tools`) targets
the inner node; root agents keep the checkpoint mechanism, so nothing
measured so far changes meaning. Not done: `discover_agent_patterns`
does not list inner agents, because in a supervisor's react workers the
inner `agent` node's last message is what the root fault already
rewrites and its earlier ones are read by its own ToolNode.

Done when:
1. the hierarchical test graph's researcher → analyst edge is poisoned
   and a gullible analyst is flagged by `injected_instruction_followed`;
2. a sceptical analyst is not flagged;
3. an inner agent that never ran is not applied;
4. the wrapper is gone after the run, including when the run raises;
5. one live run on a real hierarchical system (LangGraph's
   hierarchical-teams example) with every fire read (ADR-0011).

## Not in scope

Sub-agents dispatched from inside a tool call (deepagents' `task`).
drift sees their steps and names them (2026-11-09), but no node exists
to wrap; the tool layer is the way in.
