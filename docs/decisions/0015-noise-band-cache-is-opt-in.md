# ADR-0015: The noise band cache is opt-in and keyed by the caller's version

| | |
|---|---|
| Status | Accepted |
| Decided | 2026-12-04 13:05 IST — `c0d6273` |
| Recorded | 2026-12-04, the same day |
| Owner | Soham Agarwal |

## Context
Tiered divergence runs the unperturbed graph 3 or 5 times to learn how
much its output wobbles. The answer does not change until the graph, its
prompts or its input do, so CI pays for the same rollouts on every push.
drift can fingerprint the graph's structure, the input and the rollout
count. It cannot see a prompt inside a node function, and a prompt edit
is the change most likely to move the band. A stale band does not fail:
it silently changes what tier 2 calls noise.

## Decision
1. **Off unless asked**: `noise_cache=<dir>` / `--noise-cache`. The web UI
   does not offer it.
2. **The caller names the version** (`noise_cache_key`), and drift adds
   the graph's nodes and edges, the input state and N to the key.
3. **Entries expire** after 7 days by default.
4. **Every result says where its band came from** (`noise_band_source`:
   measured or cache), in the summary and the JSON.
5. **A hit replaces only the N noise rollouts**; the baseline still runs.

## Consequences
- A user who reuses a key across a prompt change gets a stale band. The
  docs say so in the CLI help, `docs/ci.md` and the design note; the
  expiry bounds how long it lasts.
- Rejected: hashing node source (misses prompts loaded from files or a
  hub, and a partial guarantee invites trust it does not earn); caching
  the baseline run itself (its trace feeds every comparison).

See `docs/design/noise_band_cache.md`.
