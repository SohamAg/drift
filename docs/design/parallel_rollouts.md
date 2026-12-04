# Design: running rollouts side by side

Status: shipped 2026-12-04, opt-in (`max_concurrency=`, `drift run
--concurrency N`). Author: Claude Code working under Soham's direction.

## Why

Since 2026-11-09 drift reports rates over N rollouts, because one run of
a model-backed graph is a sample, not a verdict. The price is wall time.
A run with 3 noise rollouts and 6 perturbations at `--rollouts 3` is 22
graph invocations, each several sequential model calls, all of them
spent waiting on the network one after another. In CI that is the
difference between a check people keep and one they turn off. The noise
band cache ([noise_band_cache.md](noise_band_cache.md)) removed the
noise rollouts when nothing changed; this removes the waiting from the
rest.

## What runs concurrently

| Runs | Concurrent? | Why |
|---|---|---|
| noise-band baseline rollouts | yes | independent fresh runs, each its own thread id |
| the baseline itself | no | everything else forks or compares against it |
| the N rollouts of one perturbation | yes | the same perturbed input, independent runs |
| rollouts that fork a checkpoint (mid-run timing; model, flow and agent layers) | no | each writes a branch onto the baseline's thread with `update_state`; concurrent writers on one thread are not something drift has measured LangGraph's savers under |
| different perturbations | no | see "Not done" |

`max_concurrency=1`, the default, takes the old path exactly: the same
runs in the same order (`_gather_limited` with limit 1 is a plain loop).

## What had to change for it to be correct

1. **Runtime faults keep per-run state.** A tool fault counts calls to
   find "the Nth call" and records its hits; a nested agent fault rewrites
   the first answer only. N rollouts sharing one event object would share
   one counter: the first rollout fires, the rest silently do not. Each
   concurrent rollout gets a shallow copy of the event (same canary, same
   payload, its own counters), and
   [concurrent_runtime_faults.md](concurrent_runtime_faults.md) keeps each
   copy on its own run. Without the copy, the test that checks every
   rollout fired fails.
2. **The tier-3 judge budget.** Each rollout read "calls left", awaited
   the judge, then charged what it used. Interleaved, four rollouts each
   read "2 left" and spent 8 calls against a budget of 2 (seen in the
   test with the lock removed). The read and the charge now happen under
   one asyncio lock. That serialises the divergence judge only; the graph
   runs, the detectors and the coordination judge still overlap.
3. **Order.** Results come back in rollout order (gather keeps it), so
   rollout indexes, thread ids (`p3r2`) and the representative pick are
   the same as a sequential run. A test compares the two on a
   deterministic graph field by field.

## Choosing N

The ceiling is the model provider's rate limit, not drift. Each in-flight
run makes its model calls one after another, so N runs use about N times
the requests per minute of one. drift does not retry on a 429. Since
ADR-0016 (the same night) a rollout lost to one is inconclusive rather
than a crash, and the gate fails `provider_error` instead of `crash`, so
a rate limit costs a rerun, not a false finding. Start at the number of
rollouts (3) and raise it only with headroom on the account.

## Not done

- **Different perturbations in parallel.** Each perturbation's planning
  step (applying the event to a fresh World, or locating its checkpoint)
  runs between rollouts and some of it mutates the event. Making it safe
  is possible but the win over rollout-level concurrency is small at the
  default 6 to 25 perturbations, and the order of judge charges would
  start to depend on timing.
- **Checkpoint forks.** Kept sequential (above). Worth revisiting with a
  test against `SqliteSaver` and `MemorySaver` under concurrent branches.
- ~~The dashboard server~~: done the same night (`4650f5d`): the
  adapter form's "Runs at once" field, `max_concurrency` on the run
  endpoints, recorded in the saved JSON. The Action takes it through
  `args: --concurrency 3`.
