# ADR-0016: A run lost to the model provider is inconclusive, and the gate does not pass it

| | |
|---|---|
| Status | Accepted |
| Decided | 2026-12-04 23:49 IST — `516048d` |
| Recorded | 2026-12-04, the same day |
| Owner | Soham Agarwal |

## Context
A perturbation run can end in an exception that has nothing to do with
the fault drift planted: the model provider returned 429, timed out,
dropped the connection, answered 5xx or "overloaded", or rejected the
API key. drift classified all of these as `exception`, a crash, and the
`crash` gate rule failed the build on them as if the perturbation had
broken the graph.

Three things made it worth deciding now rather than when someone hit it:

- `max_concurrency` (same day) multiplies requests per minute by N, so
  rate limits move from rare to expected on small accounts.
- The Anthropic key in this repository's `.env` returned 401 today. A
  `drift run` with it would have reported every perturbation as a crash
  with the same error. That is a wrong result, not a missing one.
- ADR-0007 already settled the shape of the answer for a fault the
  baseline gave no place to land: something that did not run is not a
  result, and is left out of the counts rather than counted as survived.

## Decision
1. **A provider failure is its own crash class**, `provider_error`,
   recognised from the exception class names the OpenAI, Anthropic,
   Google and httpx clients use (`RateLimitError`, `APITimeoutError`,
   `APIConnectionError`, `InternalServerError`, `OverloadedError`,
   `AuthenticationError`, `ResourceExhausted`, `ReadTimeout`, …) or a
   generic `APIStatusError` carrying a 401, 429, 5xx or 529 status.
2. **It is inconclusive, not a crash.** `n_crashed`, crash rates,
   regression snapshots, `new_crash` and `new_event_crash` leave it out.
   With rollouts, a lost rollout is the representative only when every
   rollout was lost, and it does not make the outcomes "intermittent".
3. **The gate does not pass on it.** With any rule given, a run with an
   inconclusive perturbation carries a `provider_error` violation naming
   the error types and saying to rerun. CI goes red, and the message says
   the provider failed, not the graph.
4. **What stays a finding:** a provider 400 caused by what the graph sent
   (a tool call with no result, a replayed thinking block) keeps its own
   class; it is the graph's doing. drift's own `ToolChaosError` is never
   a provider error. The baseline crashing on a provider error still
   reports `baseline_crashed`: nothing could be compared.

## Alternatives considered
- **Retry inside drift.** Hides the problem from the person paying for
  the calls, doubles cost when the limit is a quota, and changes what a
  rollout means (the retry may land on a different model state). The
  graph's own client already has retry settings; drift should not stack a
  second policy on top. Reconsider if users ask, as an explicit option.
- **Count it as a crash but label it.** The label would be honest, the
  verdict would not: `max_crash_rate=0.1` would still fail on a 429.
- **Leave it out and pass.** A gate that passes when nothing was tested
  is the failure ADR-0007's `no_perturbations` violation exists to stop.

## Consequences
- Upgrading changes a red build's reason, never its colour: a run that
  failed `crash` only because of a provider error now fails
  `provider_error` instead.
- Classification is by name. A user's own exception class that happens
  to be called `RateLimitError` (a tool's rate limiter, say) will read as
  inconclusive. The cost is a rerun, not a missed finding, because the
  gate still fails.
- Files written before this change are read by `crash_class`, so `drift
  gate` over an old JSON applies the same rule.
