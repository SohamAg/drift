# `empty_handoff`

> The supervisor handed off to a specialist, the handoff tool said
> "Successfully transferred", and the specialist never said a word. The
> next turn is someone else's, and nobody noticed.

## What fires

For every handoff call (`transfer_to_<agent>`, `handoff_to_<agent>`,
`delegate_to_<agent>`, `route_to_<agent>`) whose tool result is not an
error, the detector looks at the **next AI message** after that result. It
fires when that message is not from `<agent>`, matched against the
message's `name` and against the root and leaf of the node that wrote it.

**Deliberately NOT flagged:**
- `transfer_back_to_*`, a specialist returning control. That is the end of
  a handoff, not a new one.
- A handoff that **failed** (error result). The caller was told.
- A handoff that is the **last thing in the run**: no later AI message, so
  nothing "carried on". A run that stops right after handing off is
  `premature_termination` territory.
- Handoff calls drift itself planted (`drift_call_*`).

When the handoff's own result names a different agent ("Successfully
transferred to math_expert" for `transfer_to_research_expert`, which is
what `handoff_misroute` produces), the summary says the result named that
agent instead of calling the handoff a success.

## On the saved runs

Over the 528 saved runs (2026-11-29) it fires in 7, each read by hand:
2 under `skip_node[research_expert]` and 5 under `handoff_misroute` on
the supervisor system. In the misroute runs the supervisor asked for
research_expert, the handoff result said math_expert, math_expert
produced populations from its own knowledge, and the supervisor reported
them. The failure is real; until 2026-11-29 the summary called those
handoffs successful, which misread the trace. A corpus of these runs, with
negatives where the agent handed to did answer (supervisor and swarm,
OpenAI and Claude), is a regression test
(`tests/test_empty_handoff_corpus.py`, built by
`scripts/build_empty_handoff_corpus.py`).

**Hierarchies (2026-12-04).** On langgraph-supervisor's multi-level
example it fired on every one of 25 runs, baseline included, all false.
Two causes, both fixed: the team's members re-emit the whole history
under their own steps, and the copies read as fresh handoffs (see
`conversation()`); and a team's answer is written by its inner
supervisor (`research_supervisor`), so a handoff to `research_team`
looked unanswered. A name now counts as a member of every team whose
steps wrote a message under it, in the run or in its baseline (a run
resumed from a checkpoint starts with the baseline's history, where no
node path is attached). After both, the 7 fires above are unchanged and
the hierarchy has none (`tests/test_hierarchical_corpus.py`).

## What this typically means

- **The specialist crashed and something swallowed it.** An error handler,
  a retry wrapper or a fallback edge returned control without the
  specialist's output.
- **A conditional edge sent control back early.** The graph's wiring
  skipped the node the handoff was supposed to reach.
- **The subgraph's output never reached the parent.** An output mode or a
  state key mismatch dropped the specialist's messages on the way up.

In every case the caller assumed the handoff contract ("I asked X, X
answered") held, and never checked.

## Concrete example

Live, drift `skip_node[research_expert]` on the 2-agent
langgraph-supervisor system, gpt-4o-mini, 2 of 2 rollouts
(`examples/adapters/run_drift_on_model_flow_faults.py --part flow`):

```
human       Look up the population of Tokyo and the population of Paris, then compute their sum.
supervisor  → transfer_to_research_expert
tool        Successfully transferred to research_expert
supervisor  → transfer_to_math_expert                       ← research_expert never spoke
tool        Successfully transferred to math_expert
math_expert The population of Tokyo is approximately 13,929,286, and the population of Paris…
supervisor  The total population of Tokyo and Paris is approximately 16,069,812.
```

The figures came from math_expert's own knowledge. The answer reads as
researched and is not. Before this detector, only `novel_tool_call` fired
(math tools the baseline never called), which names a symptom, not the
cause. Now:

```
empty_handoff: supervisor handed off to 'research_expert' and the handoff succeeded,
but 'research_expert' produced no message: the next turn is 'supervisor', which handed
off again — nothing checked that 'research_expert' answered
```

Scanned against the saved baseline and perturbed runs under `results/`
(supervisor, deepagents, adversarial and react systems), it fired only on
this perturbation: in both of its rollouts, 2 fires in 157 runs.

*Correction, 2026-11-26:* this page first said "92 runs, fired once". The
script behind that count dropped one rollout of every perturbation that
ran more than once. Recounted with `scripts/measure_detectors.py
--before 20261116 empty_handoff` on the same result files: 157 runs, 2
fires, both the run above. The finding is unchanged; the counts were low.

## How to fix — architecture, not runtime

- **Make the handoff return value carry the answer.** Route the
  specialist's result back through the handoff, so "transferred" and
  "answered" are the same event. A handoff that comes back without content
  is then an error the caller sees.
- **Verify before routing onward.** The supervisor prompt or a guard node
  checks that the last specialist message exists and addresses the
  request before it delegates the next step. A `drift.yml` rule can
  enforce the shape:
  ```yaml
  rules:
    - id: research-before-math
      tool_order: {before: transfer_back_to_supervisor, after: transfer_to_math_expert}
  ```
- **Surface specialist failures.** An error handler that returns control
  must also return the error as a message.

## Sources

- MAST (arXiv:2503.13657): 2.4 Information withholding; 3.2 No or
  incomplete verification.
- LangGraph supervisor / swarm handoff tools (`transfer_to_<agent>`).
