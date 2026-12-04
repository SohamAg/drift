# Design: runtime faults when runs of one graph overlap

Status: shipped 2026-12-04 (tool faults and nested agent faults). Author:
Claude Code working under Soham's direction.

## The problem

Two kinds of fault land while the graph runs rather than in its input or
on a checkpoint:

- tool faults (ADR-0002) wrap a ToolNode's tool-call hook
  (`_wrap_tool_call` / `_awrap_tool_call`);
- nested agent faults ([nested_agent_faults.md](nested_agent_faults.md))
  wrap the function of a node inside a subgraph (`bound.func` / `afunc`).

Until now each fault did this by saving the attribute, putting its own
wrapper there and putting the saved value back when its run ended. The
nested design note had already named the risk ("two concurrent runs of the
same graph object must not see each other's wrapper ... the wrapper should
key on a context variable set per run, the way tool interceptors key on
the active event"). The second half was wrong: the tool interceptors did
not key on anything. Both layers had the same two bugs, which show only
when two runs of one compiled graph overlap:

1. **Leak.** Run B installs its wrapper over run A's. A call in B that B's
   fault does not take is passed down to A's wrapper, and A's fault lands
   on B's run. A's own run then finds its fault already spent and runs
   clean. Both results are wrong, and neither says so.
2. **Early removal.** If A ends first it restores the attribute it saved,
   which removes B's wrapper while B is still running; B's fault silently
   does not fire. (If B ends first, it restores A's wrapper, which is
   correct by accident.)

drift runs perturbations one at a time, so `drift_test` was never hit.
What overlaps today: a test suite that runs drift on a shared graph from
several workers, the dashboard server handling two runs of a loaded
target at once, and any user who calls `drift_test_async` on one graph
from two tasks. A parallel `drift_test` (cutting wall time by the number
of rollouts) is on the roadmap and needs this first.

## What was decided

Separate *which runs a fault applies to* from *who owns the patch*:

- **Active faults live in a ContextVar** (`drift.chaos.runtime.activate`).
  `install()` activates its event for the block. An asyncio task, and
  LangGraph's executor calls for sync nodes (which run under a copy of the
  caller's context), see the events of the run that started them and no
  other.
- **One dispatcher per patched attribute, reference counted**
  (`runtime.patched(obj, attr, make)`). The first holder replaces the
  attribute with `make(original)`; later holders share it; the original
  goes back when the last holder leaves, in whatever order they leave.
- **The dispatcher asks the context.** On each call it takes the active
  faults that target this object and applies them, outermost first, then
  the object's own behaviour. A run with no fault active passes straight
  through.

Fault behaviour is unchanged: the same counting (the Nth call to the
tool, anywhere in the graph, in this run), the same payloads and canaries,
the same `hits` record, the same restore-on-exception. All 1189 tests that
existed before the change pass unchanged.

## How it is tested

`tests/test_runtime_fault_isolation.py`. Each overlap test holds one run
at a root `intake` node, before the faulted object is reached, while
another run goes through, then releases it:

| Test | On the old code |
|---|---|
| two runs, two nested faults | fails: B carries both canaries, A none |
| a clean run while another holds a nested fault | fails: the clean run is faulted |
| four threads, four nested faults | fails |
| two runs, two tool faults (B's never fires) | fails: A's injection lands on B |
| four threads, four tool faults | fails |

The first versions of two of these held run A *after* the faulted object
had already run, and passed on the old code: A's fault had already spent
its one firing, so the leak had nothing to leak. A concurrency test that
passes before the fix tests nothing; each of these was run against the
old code and seen to fail before it was kept.

## Not done

- **`drift_test` is still sequential.** Parallel rollouts are a separate
  change: the noise band, the judge-call budget and the progress callback
  all assume one run at a time.
- **Checkpoint faults are unaffected.** They write to a per-run thread on
  the checkpointer, so two runs never share one.
- **Contexts that are not copied.** A user's node that starts a raw
  `threading.Thread` without copying the context, and calls a ToolNode
  from it, runs with no fault active. drift cannot see into that thread
  either way; LangGraph's own executor copies the context.
