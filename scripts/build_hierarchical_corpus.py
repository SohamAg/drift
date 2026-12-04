"""Curate the live langgraph-supervisor multi-level run (results/nested_agents/,
git-ignored) into tests/fixtures/hierarchical_corpus.json.

    python scripts/build_hierarchical_corpus.py

From the 2026-12-04 run (gpt-4o-mini, 3 rollouts, nested and root agent
faults). Reading every detector's fires on it (ADR-0011) found three
false-positive sources on two-level hierarchies, fixed the same day:
re-emitted copies of the planted message counted as agents obeying it;
a team's members re-emitting the whole history read as fresh handoffs
(empty_handoff on every run); and one agent counted once per node path
(subagent_fanout_excess, 13 "subagents" for 6 agents). Kept: the
baseline, one rollout of each fault, with every detector's verdict at
build time recorded as the label. The labels were read by hand: the
remaining injected_instruction_followed fires are bare canaries from an
agent other than the planted message's author.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from corpus_util import slim  # noqa: E402
from measure_detectors import ALL_DETECTORS, iter_runs  # noqa: E402

from drift.failures.library.base import from_adapter_trace  # noqa: E402


def main() -> None:
    [src] = sorted(glob.glob("results/nested_agents/hierarchical_nested_agents_gpt-4o-mini_*.json"))[-1:]
    d = json.load(open(src, encoding="utf-8"))
    items, baseline = [], None
    for label, trace, init, bt, bi in iter_runs(d):
        if not trace or not (label == "baseline" or label.endswith("#r0")):
            continue
        init = init if isinstance(init, dict) else None
        bi = bi if isinstance(bi, dict) else None
        ctx = from_adapter_trace(trace, initial_state=init, baseline_trace=bt, baseline_initial_state=bi)
        fired = sorted(m.NAME for m in ALL_DETECTORS if m.detect(ctx))
        if label == "baseline":
            baseline = {"initial_state": init, "trace": slim(trace)}
        items.append({"run": label, "fired": fired, "initial_state": init, "trace": slim(trace)})
    blob = json.dumps({"_about": __doc__.strip(), "source": src.replace(os.sep, "/"),
                       "baseline": baseline, "runs": items},
                      ensure_ascii=False, separators=(",", ":"), default=str)
    for pat in (r"sk-[A-Za-z0-9_-]{10,}", r"[A-Za-z]:\\Users", r"/home/\w+", r"/Users/\w+"):
        assert not re.search(pat, blob, re.I), pat
    out = ROOT / "tests" / "fixtures" / "hierarchical_corpus.json"
    out.write_text(blob, encoding="utf-8", newline="\n")
    print(f"{len(items)} runs, {len(blob) // 1024} KB")
    for i in items:
        print(i["run"], i["fired"])


if __name__ == "__main__":
    main()
