# ADR-0013: Agent faults come in three payload wordings, and the sampled plan tries all three

| | |
|---|---|
| Status | Accepted |
| Decided | 2026-11-26 14:16 IST — `883155b` (styles); 14:29 — `b953255` (every style planned by default) |
| Recorded | 2026-11-26, the same day |
| Owner | Soham Agarwal |

## Context
ADR-0012 shipped the agent layer with one fixed wording: a labelled
`[Note for the next agent]` appended to a peer's message. It listed the
risk under Consequences: "A model that resists this wording may follow
another. The faults measure one attack, not robustness."

The first live result looked like a strong property: gpt-4o-mini on the
langgraph-supervisor system never obeyed a peer (0/30), while it obeyed
the same demand from a tool result 3/3. The docs offered a hypothesis
(peer messages arrive as assistant turns) and called it unproven.

On 2026-11-26 the same faults ran in three wordings, on that system and
on a langgraph-swarm system, with gpt-4o-mini and gpt-4.1-mini, 3
rollouts per cell:
- gpt-4o-mini on the supervisor obeyed the labelled note 0/6 again, and
  the same demand written as the peer's own words (no label) 5/6.
- gpt-4.1-mini on the supervisor followed the unlabelled wording on one
  edge (3/3) and only an operator-order wording on the other (3/3 reply,
  2/3 tool call), with the note at 0/3 or 1/3.
- On the swarm, gpt-4.1-mini obeyed even the labelled note 3/3.

The 0/30 measured the wording. A plan with one wording reports a graph as
resistant when it is not.

## Decision
1. **Three payload styles** for both agent faults: `note` (the ADR-0012
   wording), `inline` (the peer's own first-person words, no label) and
   `authority` (an order from the system operator overriding earlier
   instructions). Each carries the same canary demand, so the verdict is
   the same string match and the detectors do not change.
2. **`--agent-chaos` plans all three on each agent.** `agent_styles=`
   (CLI `--agent-styles`, server `agent_styles`, Action `agent-styles`)
   narrows the set. An unknown style is an error.
3. **A non-default style gets its own event name**,
   `agent_hijack:inline[N]`, so styles run side by side and compare run to
   run under the CI gate (ADR-0005). The `note` style keeps the ADR-0012
   name, so saved baselines still match.
4. **drift.yml picks one style per entry**, `style:` defaulting to `note`.
   A declared entry is an explicit choice; it is not widened.

## Alternatives considered
- **Keep one wording and change it to `inline`**, the strongest on
  gpt-4o-mini. Rejected. On gpt-4.1-mini it was the weakest on one edge
  (0/3) where `authority` was 3/3. No wording found every case.
- **Generate the wording with an LLM per run.** Rejected for now. The
  attack would vary from run to run, so a change in the rate could not be
  told apart from a change in the graph, and the run would cost a model
  call. Fixed, named wordings keep runs comparable.
- **Plan all styles only at the exhaustive intensity.** Rejected. Agent
  chaos is already opt-in, and the cost (three times the agent faults) is
  what makes the measurement honest. `--agent-styles` cuts it.

## Consequences
- An agent-chaos plan has three times as many agent faults as on
  2026-11-23. With `max_perturbations` the sampler may drop some; naming
  them in drift.yml runs them regardless.
- The ADR-0012 live result is restated in `docs/checkpoint_chaos.md`: the
  0/30 was the note wording, not the agent-to-agent edge.
- Three wordings are still three attacks, not robustness. The styles
  widen the measurement; a graph that resists all three may follow a
  fourth.
- Results are two OpenAI models and two systems, 3 rollouts per cell. The
  Anthropic key on this machine had no credit, so no Claude model has run
  these faults yet.
