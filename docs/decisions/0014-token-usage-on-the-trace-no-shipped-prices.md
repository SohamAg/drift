# ADR-0014: Token usage rides on the trace, not the state; drift ships no prices

| | |
|---|---|
| Status | Accepted |
| Decided | 2026-12-04 12:51 IST — `242b41b` (usage on the trace); 13:14 — `5723768` (user-supplied price table) |
| Recorded | 2026-12-04, the same day |
| Owner | Soham Agarwal |

## Context
drift could not say what a run cost. Every langchain `AIMessage` carries
`usage_metadata`, but drift's message normalisation drops it on purpose:
it differs on every call, and kept in the state it would make `messages`
diverge on every perturbation (the reason normalisation exists, see the
comment above `_message_to_dict`). Regression tracking listed token
counts as missing since 2026-10-19.

## Decision
1. **Usage is recorded on the trace record of the step that wrote the
   message** (`usage: {input_tokens, output_tokens, total_tokens, calls,
   models}`), read from the raw message before normalisation. The state,
   divergence and every detector are unchanged. Totals are always derived
   from the trace, never stored a second time.
2. **Each message is counted once per run**, by message id (object
   identity without one), because LangGraph reports a sub-agent's message
   in its own step and again in the parent's update.
3. **No usage is `None`, not `0`.** Invoke-only graphs and models that do
   not report usage say "not recorded", and every rule that reads tokens
   (`max_tokens`, `max_cost`, token regression) skips with a note.
4. **The regression signal is the baseline**, the same input every run:
   +50% and at least 500 tokens, as a whole and per agent.
5. **drift ships no prices.** `--price-table` takes the user's table;
   unpriced models are named and left out of the total.

## Consequences
- Saved results grow by one small dict per model step.
- Baseline noise rollouts and tier-3 judge calls are not in the token
  total (documented in `AdapterResult.token_usage`).
- The thresholds are not calibrated on tracked history yet; when there is
  enough of it, they get the ADR-0011 treatment.
- A provider that names models differently from the table's keys shows up
  as "not priced", which is visible, rather than as a wrong number.

See `docs/design/token_usage.md`.
