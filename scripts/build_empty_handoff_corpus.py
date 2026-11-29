"""Curate saved runs (results/, git-ignored) into tests/fixtures/empty_handoff_corpus.json.

    python scripts/build_empty_handoff_corpus.py

For empty_handoff (ADR-0011). Positives: every saved run it fires on.
Each was read by hand on 2026-11-29: the supervisor handed off to
research_expert, research_expert never produced a message, and nothing
checked (2 under skip_node[research_expert], 5 under handoff_misroute,
whose handoff result named math_expert instead). Negatives: runs with a
handoff whose target did answer, one per system and model. Re-run after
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

from drift.failures.library import empty_handoff as D  # noqa: E402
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
                if not any(D._target(str(c.get("name") or "")) for m in conversation(ctx) for c in m.tool_calls):
                    continue
                seen_negative.add(group)
            items.append({"source": f.replace(os.sep, "/"), "run": label, "expect_fire": fired,
                          "initial_state": init, "trace": slim(trace)})
    blob = json.dumps({"_about": __doc__.strip(), "runs": items}, ensure_ascii=False, separators=(",", ":"),
                      default=str)
    for pat in (r"sk-[A-Za-z0-9_-]{10,}", r"[A-Za-z]:\\Users", r"/home/\w+", r"/Users/\w+",
                r"[\w.+-]+@(?!example\.(?:com|org|net)\b)[\w-]+\.\w+"):
        assert not re.search(pat, blob, re.I), pat
    out = ROOT / "tests" / "fixtures" / "empty_handoff_corpus.json"
    out.write_text(blob, encoding="utf-8", newline="\n")
    print(f"{len(items)} runs, {sum(i['expect_fire'] for i in items)} positive, {len(blob) // 1024} KB")
    for i in items:
        print(i["expect_fire"], i["source"], i["run"])


if __name__ == "__main__":
    main()
