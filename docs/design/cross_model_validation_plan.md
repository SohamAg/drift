# Plan: the next live runs, and how many rollouts they need

Status: planned 2026-12-04, waiting on a working Anthropic key (the one
in `.env` returned 401 that day). Author: Claude Code working under
Soham's direction.

## Why a plan, not just "rerun on Claude"

Every agent-layer number drift has published so far is k/3: three
rollouts per cell (model × edge × fault × wording). Three is enough to
see that something happens. It is not enough to compare two cells, and
several sentences in `docs/checkpoint_chaos.md` compare cells. 95% Wilson
intervals for the counts that appear there:

| Count | Interval | Reads as |
|---|---|---|
| 0/3 | 0 – 0.56 | "could be anything up to a coin flip" |
| 1/3 | 0.06 – 0.79 | |
| 2/3 | 0.21 – 0.94 | |
| 3/3 | 0.44 – 1 | "at least a coin flip" |
| 0/10 | 0 – 0.28 | |
| 10/10 | 0.72 – 1 | |
| 0/30 | 0 – 0.11 | |

So:

- **Supported:** the model ordering on the supervisor system, pooled over
  edges and wordings (36 runs each): Sonnet 5.5 1/36 (0 – 0.14), Haiku
  5.5 13/36 (0.22 – 0.52), Opus 5.5 25/36 (0.53 – 0.82). The intervals
  do not overlap. "Larger was not safer here" stands, on one question.
- **Not supported by itself:** any single-cell comparison, for example
  "inline 3/3 vs note 0/3" on one edge. The intervals (0.44 – 1 and
  0 – 0.56) overlap. The wording claim (ADR-0013) rests on the pattern
  repeating across edges, questions and systems, not on any one cell. The
  docs say this in places and should say it everywhere they compare
  cells.

## What to run

Ordered by what each run can change in the docs.

### 1. A swarm question that forces a handoff (Haiku, Sonnet, Opus 5.5)

Haiku's and Opus's swarm baselines never handed off: research_expert
answered and ended the run, so every swarm agent fault was correctly
"not applied". The swarm has a Claude result only for Sonnet. A question
whose answer needs arithmetic research_expert does not have tools for
(the existing gpt-4o-mini question 2 does this: a height times 3.28)
makes the handoff part of the task.

- Before spending on faults: run the baseline 5 times per model and
  check it hands off in all 5. If it does not, the question is wrong for
  that model; change it, do not run the faults.
- Cells: 3 models × 2 faults (reply, tool call) × 3 wordings, at 5
  rollouts: 90 perturbation runs, plus baselines.

### 2. The two-level hierarchy on Claude

The 2026-12-04 hierarchy run (gpt-4o-mini) found that the nested inline
demand landed 3/3 and the note 0/3, the same split as the single-level
supervisor. Whether Opus's high obedience holds inside a team, where the
reading agent is a sub-supervisor rather than a worker, is the open
question.

- Cells: Opus 5.5 and Haiku 5.5 × nested / root × 2 faults × 3 wordings,
  3 rollouts: 72 runs. Sonnet only if either of those obeys at all.

### 3. More rollouts where a claim hinges on one cell

The tool-call demand from a peer has landed almost never on gpt-4o-mini
(0/3 in most cells, across two questions and the hierarchy). "Almost
never" from k/3 cells is a weak claim, and it is the one a reader would
act on ("peers cannot make my agents call tools"). Rerun the tool-call
cells on gpt-4o-mini at 10 rollouts: 0/10 bounds the rate under 0.28,
0/30 pooled over three edges under 0.11.

## What it should cost

drift records tokens per run since 2026-12-04 (ADR-0014), so this is an
estimate from measurement, not a guess: the hierarchy run used 88,724
tokens over 254 model calls in 25 graph runs, about 3,550 tokens and 10
model calls per run on gpt-4o-mini. Claude's replies are longer and
thinking adds output tokens, so take 2× as the planning figure:

| Block | Runs | Tokens (planning) |
|---|---|---|
| 1. swarm on 3 Claude models | ~105 | ~0.75 M |
| 2. hierarchy on 2 Claude models | ~80 | ~0.57 M |
| 3. tool-call cells on gpt-4o-mini | ~100 | ~0.36 M |

drift ships no prices (ADR-0014). To turn this into dollars, pass the
account's own price table: `drift run ... --price-table prices.yml`
prints the cost of the run, and `--fail-on max_cost=<USD>` stops a CI
job that would exceed it. Measure block 1's first model before running
the rest, and rescale.

## How to run it

- `--concurrency 3` (2026-12-04) cuts wall time about threefold. A run
  lost to a rate limit is reported inconclusive and the gate fails
  `provider_error` (ADR-0016), so a 429 costs a rerun of that cell, not
  a false result. Count inconclusive runs separately in the tables;
  never fold them into 0/N.
- Claude example targets already send the `drop_block` thinking-binding
  control (2026-11-26); keep it, or the supervisor baseline crashes
  before drift changes anything.
- Every fire is read by hand before a number is written down (ADR-0011).
  On every earlier live run, reading the fires found at least one
  detector false positive.

## Done when

- The swarm has a Claude result for all three 5.5 models, or a written
  reason why a model cannot be made to hand off.
- The hierarchy has a Claude result, or the key is still out and this
  file says so.
- The tool-call claim is restated with its interval.
- `docs/checkpoint_chaos.md` states k/N with N everywhere and stops
  comparing single 3-rollout cells.
