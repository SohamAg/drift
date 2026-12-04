# Design: caching the noise band

Status: shipped 2026-12-04, opt-in. Author: Claude Code working under
Soham's direction.

## Problem

In `divergence_mode="tiered"` with `baseline_rollouts=N`, drift runs the
unperturbed graph N times before any chaos, to learn how much the graph's
output wobbles on its own (`FieldNoiseBand`). Tier 2 then calls a
perturbed run's change "noise" if it stays inside that band. The
`balanced` preset uses N=3, `thorough` and `exhaustive` N=5.

Those N runs are the same every time the graph and its input have not
changed. In an edit-run loop, or a CI job that runs on every push, they
are paid again and again for the same answer. On the supervisor example
with gpt-4o-mini one baseline used 991 tokens (2026-12-04; the whole
call, baseline plus two faults, took 18 s). `thorough` runs five of those
before a single fault is tried.

## What can and cannot be cached

The band depends on three things:

1. the graph: its nodes, edges, prompts, models, tools and their mocks;
2. the input state;
3. N.

drift can fingerprint (3) and (2) exactly, and the graph's *structure*
(node names and edges from `graph.get_graph()`). It cannot see a prompt
string inside a node function, a model name in a closure, or a tool
mock's return value. A prompt edit is the single most common change, and
it is exactly the change that moves the noise band.

So a cache keyed only on what drift can see would return a stale band
after a prompt edit, and a stale band does not fail loudly: it widens or
narrows what tier 2 calls noise, and divergence quietly appears or
disappears. That is worse than paying for the rollouts.

## Decision

- **Opt-in.** `noise_cache=<dir>` turns it on. Nothing is cached by
  default, and the web UI does not offer it.
- **The caller names the version.** `noise_cache_key="<string>"` is part
  of the key: a git SHA of the prompts, a model name plus a prompt
  version, whatever the caller already has. drift documents that the key
  must change when anything the graph sends a model changes.
- **drift adds what it can see.** The cache key is a SHA-256 over the
  caller's key, drift's structural fingerprint of the graph, the canonical
  JSON of the input state, and N. A new node, a rewired edge, a different
  question or a different N is a miss even with the same caller key.
- **Entries expire.** `noise_cache_max_age_days` (default 7). Model
  providers change behaviour under the same model name.
- **Results say where the band came from.** `AdapterResult.noise_band_source`
  is `"measured"`, `"cache"` or `""` (no band). The shaped JSON and
  `summary_lines()` carry it, so a reader of a CI log can tell a cached
  band from a measured one.
- **A hit still runs the baseline once.** The band replaces the N noise
  rollouts, not the baseline run every perturbation is compared against.

## Storage

One JSON file per key under the cache directory:

```json
{"version": 1, "created_at": 1764838800.0, "n_rollouts": 5,
 "graph_fingerprint": "…", "state_sha256": "…", "caller_key": "prompts@3f2a9c1",
 "bands": {"messages": {"name": "messages", "sample_count": 5, …}}}
```

A file that does not parse, has another version, or is older than the
limit is a miss and is overwritten by the fresh measurement.

## Rejected

- **Hashing node source with `inspect.getsource`**: catches a prompt
  literal inside a node function, misses prompts loaded from files,
  hub, or config, and breaks on lambdas and C extensions. A partial
  guarantee is the dangerous kind here.
- **Caching the whole baseline run**: the baseline's trace feeds the
  detectors and every comparison; serving a cached one would make every
  run's findings depend on an old run.
- **Caching perturbation results** (FUTURE_DIRECTIONS' "regression mode"):
  separate design. A perturbation's outcome is the thing under test.
