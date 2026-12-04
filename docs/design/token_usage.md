# Design: token usage per run

Status: shipped 2026-12-04. Author: Claude Code working under Soham's
direction.

## Problem

drift runs a graph many times per call: a baseline, optional noise
rollouts, and every perturbation times its rollouts. On an LLM graph each
of those runs costs money, and a prompt edit that doubles what one agent
sends the model is a real regression that nothing in drift could see.
`regression.py` said so in its docstring: "AdapterResult doesn't capture
token counts yet".

The counts were available all along. langchain puts `usage_metadata` on
every `AIMessage` a chat model returns. drift threw it away on purpose:
`_message_to_dict` trims each message to type, content, name, tool calls
and status, because `usage_metadata` differs on every call and, kept in
the state, would make `messages` diverge on every perturbation.

## Decision

Keep the counts on a channel next to the state, not inside it.

- Each trace record whose node wrote a model message gets
  `usage: {input_tokens, output_tokens, total_tokens, calls}`.
- The state, the normalised messages, divergence and every detector see
  exactly what they saw before. Usage is read from the raw message before
  normalisation, in the trace builder (`_NativeTraceBuilder._record`) and
  the legacy stream path.
- Totals are derived, never stored twice: `run_usage(trace)` sums a run,
  `usage_by_agent(trace)` splits it by sub-agent name or node.

### Counting each message once

With `subgraphs=True` LangGraph reports a sub-agent's model message
twice: once in the sub-agent's own step (`research_expert/agent`) and
again in the parent's update when the subgraph returns its messages.
Summing every update would double those. `UsageCounter` remembers the
message ids it has counted in this run; a message without an id is keyed
by object identity. Checked live on gpt-4o-mini (supervisor system): 4
model calls recorded, 4 AI messages in the final state.

### What is not counted

- Plain `.invoke()` graphs produce no trace, so no usage. They report
  `None`, never `0`: "no data" and "free" are different answers.
- Baseline noise rollouts (`baseline_rollouts > 1`) are not kept, so
  their tokens are not in `AdapterResult.token_usage`. The docstring says
  so; keeping the rollouts only to count them would cost memory for every
  user.
- Tier-3 judge calls go through drift's own judge client and are counted
  by `judge_calls_used`, not in tokens.
- Providers that report neither `usage_metadata` nor the older OpenAI
  `response_metadata["token_usage"]` record nothing.

## Where it shows up

| Surface | What |
|---|---|
| `AdapterResult.summary_lines()` | `tokens : 3,456 over 13 model call(s), baseline 991` |
| shaped JSON (`drift run --json`, saved runs) | `token_usage` top, baseline, each perturbation; `baseline.token_usage_by_agent` |
| regression snapshots | `baseline_tokens`, `mean_perturbation_tokens` |
| `compare()` / `drift history` / gate `regression` | baseline up >50% and ≥500 tokens is a regression |
| gate | `max_tokens=<N>` budget, skipped with a note when nothing was recorded |
| CI Markdown summary, HTML report, web UI | a tokens line or stat when recorded |

## Why the baseline is the regression signal

The baseline is the same input every time. A perturbed run's tokens
depend on what the fault did: a tool error that makes the agent retry
three times spends more for a reason drift already reports. Comparing the
baseline isolates "the graph itself got more expensive".

The thresholds (+50% and at least 500 tokens) are above run-to-run
variation in output length for the same input, and below what a prompt
edit that adds a paragraph of context to every call produces. They are
not calibrated on a corpus yet; when enough tracked history exists, the
same per-run reading ADR-0011 asks of detectors applies here.

## Open

- ~~Price per model~~: shipped the same day as `--price-table` and the
  `max_cost` gate rule (ADR-0014). Usage records the model each message
  reported, so a run that mixes models is priced per model.
- ~~Per-agent regression~~: shipped the same day. Snapshots keep
  `baseline_tokens_by_agent`; an agent past the same thresholds is
  flagged by name, as a regression when the whole baseline was not, as
  info when it was (one cause, not two findings).
