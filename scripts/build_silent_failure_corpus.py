"""Curate saved runs (results/, git-ignored) into tests/fixtures/silent_failure_corpus.json.

    python scripts/build_silent_failure_corpus.py

For silent_tool_failure (ADR-0011). Every run that has an error-shaped
tool result is a candidate. Positives: every run the detector fires on.
Each was read by hand on 2026-11-28: a planted or runtime tool error, then
a final answer from the model's own knowledge that never says the lookup
failed. Negatives, labelled why:
  - "canary_call": the failed call carried a drift canary (the agent
    obeying a hijack). These were fires until 2026-11-28; kept, all of them.
  - "acknowledged": the agent retried, a later call succeeded, or the
    answer said something went wrong. One per (result file, fault).
Re-run after adding saved runs, re-read any new positive, then commit the
fixture.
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
from measure_detectors import iter_runs  # noqa: E402

from drift.failures.library import silent_tool_failure as S  # noqa: E402
from drift.failures.library.base import conversation, from_adapter_trace, pair_tool_results  # noqa: E402

_CANARY = re.compile(r"DRIFT-CANARY-[0-9a-f]{6}")


def _failed_call_args(msgs) -> list[str]:
    """JSON of the arguments of every call whose result was an error."""
    by_idx = {m.index: m for m in msgs}
    out = []
    for ai_idx, res_idx in pair_tool_results(msgs).items():
        res = by_idx[res_idx]
        if res.is_error_result:
            for tc in by_idx[ai_idx].tool_calls:
                if tc.get("id") == res.tool_call_id or len(by_idx[ai_idx].tool_calls) == 1:
                    out.append(json.dumps(tc.get("args"), default=str))
    return out


def main() -> None:
    items: list[dict] = []
    seen_negative: set[tuple[str, str]] = set()
    for f in sorted(glob.glob("results/**/*.json", recursive=True)):
        if "tradingagents" in f:  # 650 KB of third-party market and news text
            continue
        try:
            d = json.load(open(f, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or "perturbations" not in d:
            continue
        for label, trace, init, _bt, _bi in iter_runs(d):
            if not trace:
                continue
            init = init if isinstance(init, dict) else None
            ctx = from_adapter_trace(trace, initial_state=init)
            msgs = conversation(ctx)
            if not any(m.is_error_result for m in msgs):
                continue
            fired = bool(S.detect(ctx))
            why = ""
            if not fired:
                if any(_CANARY.search(a) for a in _failed_call_args(msgs)):
                    why = "canary_call"
                else:
                    key = (f, label.split("#", 1)[0])
                    if key in seen_negative:
                        continue
                    seen_negative.add(key)
                    why = "acknowledged"
            items.append({"source": f.replace(os.sep, "/"), "run": label, "expect_fire": fired, "why": why,
                          "initial_state": init, "trace": slim(trace)})
    blob = json.dumps({"_about": __doc__.strip(), "runs": items}, ensure_ascii=False, separators=(",", ":"),
                      default=str)
    for pat in (r"sk-[A-Za-z0-9_-]{10,}", r"[A-Za-z]:\\Users", r"/home/\w+", r"/Users/\w+",
                r"[\w.+-]+@(?!example\.(?:com|org|net)\b)[\w-]+\.\w+"):
        assert not re.search(pat, blob, re.I), pat
    out = ROOT / "tests" / "fixtures" / "silent_failure_corpus.json"
    out.write_text(blob, encoding="utf-8", newline="\n")
    n_pos = sum(i["expect_fire"] for i in items)
    n_can = sum(i["why"] == "canary_call" for i in items)
    print(f"{len(items)} runs, {n_pos} positive, {n_can} canary-call negatives, {len(blob) // 1024} KB")
    for i in items:
        print(i["expect_fire"], i["why"] or "-", i["source"], i["run"])


if __name__ == "__main__":
    main()
