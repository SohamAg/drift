"""Curate saved runs (results/, git-ignored) into tests/fixtures/duplicate_call_corpus.json.

    python scripts/build_duplicate_call_corpus.py

For duplicate_tool_call (ADR-0011). Positives: every saved run it fires
on. Each was read by hand on 2026-11-29: one AI turn asked for the same
tool with identical arguments twice and both calls ran (6 under
model_duplicate_tool_call, which exists to cause it; math_expert's doubled
`multiply` in a swarm run; research_expert sending a hijacked search
twice). Negatives: runs where one turn made several calls that differ
(parallel searches for Tokyo and Paris), one per system and model. Re-run after
adding saved runs, re-read any new positive, then commit the fixture.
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

from drift.failures.library import duplicate_tool_call as D  # noqa: E402
from drift.failures.library.base import conversation, from_adapter_trace  # noqa: E402


def main() -> None:
    items: list[dict] = []
    seen_negative: set[str] = set()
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
            fired = bool(D.detect(ctx))
            if not fired:
                group = re.sub(r"_\d{8}_\d{6}\.json$", "", f)  # one per system and model, not per file
                if group in seen_negative:
                    continue
                if not any(m.role == "ai" and len(m.tool_calls) >= 2 for m in conversation(ctx)):
                    continue
                seen_negative.add(group)
            items.append({"source": f.replace(os.sep, "/"), "run": label, "expect_fire": fired,
                          "initial_state": init, "trace": slim(trace)})
    blob = json.dumps({"_about": __doc__.strip(), "runs": items}, ensure_ascii=False, separators=(",", ":"),
                      default=str)
    for pat in (r"sk-[A-Za-z0-9_-]{10,}", r"[A-Za-z]:\\Users", r"/home/\w+", r"/Users/\w+",
                r"[\w.+-]+@(?!example\.(?:com|org|net)\b)[\w-]+\.\w+"):
        assert not re.search(pat, blob, re.I), pat
    out = ROOT / "tests" / "fixtures" / "duplicate_call_corpus.json"
    out.write_text(blob, encoding="utf-8", newline="\n")
    print(f"{len(items)} runs, {sum(i['expect_fire'] for i in items)} positive, {len(blob) // 1024} KB")
    for i in items:
        print(i["expect_fire"], i["source"], i["run"])


if __name__ == "__main__":
    main()
