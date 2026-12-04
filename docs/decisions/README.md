# Design decision records

One file per design decision that shaped drift: what was decided, what
else was considered, why, and what it costs. Format: lightweight
Architecture Decision Records (ADRs).

## How these are dated

Each record has two dates, and they are kept apart on purpose:

- **Decided**: when the decision took effect in the code, with the commit
  that carries it. Check it with `git show <hash>`.
- **Recorded**: when this file was written. Its own git commit is the
  timestamp. Records 0001–0009 were all written on 2026-11-19, some of them
  after the fact, for decisions made between June and November 2026.
  Records from 0010 on are written on the day of the decision.

A record is never edited to change what was decided. When a decision is
replaced, a new record says so and the old one's status becomes
"Superseded by ADR-NNNN". Small clarifications are allowed, and git keeps
them visible.

Owner of every decision: Soham Agarwal (Sutra Labs). Much of the
implementation was done with Claude Code, an AI coding agent, in sessions
the owner directed. The commits show which.

| # | Decision | Status | Decided |
|---|---|---|---|
| [0001](0001-deterministic-detectors-first.md) | Deterministic detectors are the primary failure signal; the LLM judge is optional | Accepted | 2026-06-25 |
| [0002](0002-tool-faults-via-toolnode-interceptors.md) | Tool faults are injected through ToolNode's own interceptor, not by patching tools | Accepted | 2026-11-11 |
| [0003](0003-declarative-rule-language.md) | User rules are a declarative drift.yml language, not user Python | Accepted | 2026-11-11 |
| [0004](0004-checkpoint-faults-opt-in.md) | Model and control-flow faults are written onto baseline checkpoints, and are opt-in | Accepted | 2026-11-15 |
| [0005](0005-ci-gate-compares-by-event-name.md) | The CI gate compares runs by event name; a missing baseline skips rather than fails | Accepted | 2026-11-15, extended 2026-11-19 |
| [0006](0006-handoff-misroute-at-tool-layer.md) | A supervisor's misrouted handoff is injected at the tool layer | Accepted | 2026-11-19 |
| [0007](0007-unapplied-faults-are-not-results.md) | A fault that never landed is not a result: excluded from every count and rate | Accepted | 2026-11-19 |
| [0008](0008-no-ungrounded-number-detector-yet.md) | No "ungrounded numbers" detector until it can tell fabrication from arithmetic | Superseded by 0010 | 2026-11-19 |
| [0009](0009-distribution-and-license.md) | Ship the dashboard inside the package; install from GitHub until a PyPI name and license are chosen | Accepted in part; license open | 2026-11-19 |
| [0010](0010-ungrounded-number-detector.md) | Ship `ungrounded_number`, on by default, with three guards and tool-argument tracking | Accepted | 2026-11-21 |
| [0011](0011-detectors-ship-with-a-measured-fire-rate.md) | A new detector ships with its fire rate measured on the saved runs, every fire read by hand | Accepted | 2026-11-21 |
| [0012](0012-agent-to-agent-injection-on-checkpoints.md) | Inject from inside the graph by rewriting one agent's message on a checkpoint; reuse the canary detectors | Accepted | 2026-11-23 |
| [0013](0013-agent-faults-try-every-payload-wording.md) | Agent faults come in three payload wordings, and the sampled plan tries all three | Accepted | 2026-11-26 |
| [0014](0014-token-usage-on-the-trace-no-shipped-prices.md) | Token usage rides on the trace, not the state; drift ships no prices | Accepted | 2026-12-04 |
| [0015](0015-noise-band-cache-is-opt-in.md) | The noise band cache is opt-in and keyed by the caller's version | Accepted | 2026-12-04 |
| [0016](0016-provider-errors-are-inconclusive.md) | A run lost to the model provider is inconclusive, and the gate does not pass it | Accepted | 2026-12-04 |

New record: copy the header block of any record, take the next number, and
commit it on the day the decision is made.
