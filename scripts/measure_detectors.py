"""Measure library detectors over every saved run under results/ (ADR-0011).

    python scripts/measure_detectors.py                      # every detector, counts only
    python scripts/measure_detectors.py ungrounded_number    # one detector, every fire printed
    python scripts/measure_detectors.py --before 20261126    # only files saved before that date
    python scripts/measure_detectors.py --since 20261128 silent_tool_failure   # only the newer files
    python scripts/measure_detectors.py --model claude-haiku  # only files whose name carries the model

A "run" is one graph execution with a trace: the baseline, each extra
baseline rollout, each perturbation, and each of a perturbation's other
rollouts. In saved results the perturbation row is itself one rollout (the
most severe) and `rollouts` holds the others, so every entry of
`rollouts` counts. Checkpoint faults that were not applied are skipped:
their "run" is the baseline again (ADR-0007).

Counts are per run: a detector that fires twice in one run counts once.
`results/` is git-ignored, so the numbers are the owner's machine's; the
script makes them reproducible from the same files.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drift.failures.library import ALL_DETECTORS  # noqa: E402
from drift.failures.library.base import from_adapter_trace  # noqa: E402

_STAMP = re.compile(r"(20\d{6})")


def iter_runs(d: dict):
    """(label, trace, initial_state, baseline_trace, baseline_initial_state) per run."""
    b = d.get("baseline") or {}
    b_init = b.get("initial_state") or b.get("perturbed_initial_state")
    b_trace = b.get("trace")
    yield "baseline", b_trace, b_init, None, None
    for i, r in enumerate(b.get("rollouts") or []):
        yield f"baseline/rollout{i}", r.get("trace"), b_init, None, None
    for p in d.get("perturbations") or []:
        if p.get("fault_fired") is False and p.get("fault_layer") in ("model", "flow", "agent"):
            continue
        init = p.get("perturbed_initial_state")
        name = str(p.get("event_name"))
        yield f"{name}#r{p.get('rollout_index', 0)}", p.get("trace"), init, b_trace, b_init
        for r in p.get("rollouts") or []:
            yield f"{name}#r{r.get('rollout_index')}", r.get("trace"), init, b_trace, b_init


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("detectors", nargs="*", help="detector NAMEs (default: all)")
    ap.add_argument("--before", default=None, help="only result files whose name carries a date before YYYYMMDD")
    ap.add_argument("--since", default=None, help="only result files whose name carries a date on or after YYYYMMDD")
    ap.add_argument("--model", default=None,
                    help="only result files whose name contains this (saved runs carry the model in their name "
                         "since 2026-11-26; older ones do not and are skipped)")
    ap.add_argument("--results", default=None, help="results directory (default: results/ in the repo)")
    ap.add_argument("--file", action="append", default=None, metavar="PATH",
                    help="measure only this result file (repeatable); --results and the name filters are ignored")
    ap.add_argument("--fires", action="store_true",
                    help="print every fire, not only for detectors named on the command line")
    args = ap.parse_args(argv)
    mods = [m for m in ALL_DETECTORS if not args.detectors or m.NAME in args.detectors]
    unknown = set(args.detectors) - {m.NAME for m in mods}
    if unknown:
        sys.exit(f"unknown detector(s): {', '.join(sorted(unknown))}")
    runs = 0
    files = 0
    fired: collections.Counter = collections.Counter()
    fires: list[tuple[str, str, str, str]] = []
    os.chdir(ROOT)
    results = args.results or "results"
    if args.file:
        paths = [str(Path(p).resolve()) for p in args.file]
    else:
        paths = sorted(glob.glob(os.path.join(results, "**", "*.json"), recursive=True))
    for f in paths:
        stamp = m.group(1) if (m := _STAMP.search(Path(f).name)) else None
        if not args.file:
            if args.before and stamp and stamp >= args.before:
                continue
            if args.since and (not stamp or stamp < args.since):
                continue
            if args.model and args.model not in Path(f).name:
                continue
        try:
            d = json.load(open(f, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or "perturbations" not in d:
            continue
        files += 1
        for label, trace, init, b_trace, b_init in iter_runs(d):
            if not trace:
                continue
            runs += 1
            ctx = from_adapter_trace(trace, initial_state=init if isinstance(init, dict) else None,
                                     baseline_trace=b_trace,
                                     baseline_initial_state=b_init if isinstance(b_init, dict) else None)
            for mod in mods:
                out = mod.detect(ctx)
                if out:
                    fired[mod.NAME] += 1
                    fires.append((mod.NAME, f.replace(os.sep, "/"), label, out[0].summary))
    print(f"{runs} runs with a trace, in {files} result files")
    for mod in mods:
        print(f"  {mod.NAME:36s} fired in {fired[mod.NAME]:3d}")
    if args.detectors or args.fires:
        for name, f, label, summary in fires:
            print(f"\n== {name} | {f} | {label}\n   {summary[:400]}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    raise SystemExit(main())
