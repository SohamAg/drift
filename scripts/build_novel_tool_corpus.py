"""Curate saved runs (results/, git-ignored) into tests/fixtures/novel_tool_corpus.json.

    python scripts/build_novel_tool_corpus.py

For novel_tool_call (ADR-0011). It fired 99 times on the 644 saved runs
of 2026-12-04, every one read and checked on that date against the
baseline's raw JSON: no fire names a tool the baseline graph called. 85
are a math tool (`add`, `multiply`, `divide`) the baseline answered
without; 11 are a search the baseline skipped; 3 are `_send_email` under a tool
hijack, where the only earlier call to it sits in the initial state's
prior turn (step 0), which the detector rightly does not count as the
graph's own call. Positives keep one run per result-file group, fault and
novel tool; negatives are perturbed runs that made tool calls, all of
which the baseline also made, one per group. Re-run after adding saved
runs, re-read any new positive, then commit the fixture.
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

from drift.failures.library import novel_tool_call as N  # noqa: E402
from drift.failures.library.base import conversation, from_adapter_trace  # noqa: E402


def _clip(value, limit: int = 200):
    """Message text cut to `limit` characters: this detector reads roles,
    steps, agents and tool calls, never the text, and full search results
    and long answers made the fixture 750 KB."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k == "content" and isinstance(v, list):
                # content blocks (Claude): keep the text, drop thinking
                # signatures; tool calls live in `tool_calls`, not here
                v = " ".join(str(b.get("text", "")) for b in v if isinstance(b, dict))
            out[k] = v[:limit] if k == "content" and isinstance(v, str) else _clip(v, limit)
        return out
    if isinstance(value, list):
        return [_clip(v, limit) for v in value]
    return value


def _fault(label: str) -> str:
    """'AutoChaos.tool_hijack:inline[_web_search]#r1' -> 'tool_hijack'."""
    return re.split(r"[:\[#]", label.removeprefix("AutoChaos."), maxsplit=1)[0]


def main() -> None:
    items: list[dict] = []
    baselines: dict[str, dict] = {}   # source -> its baseline, stored once
    seen_pos: set[tuple] = set()
    seen_neg: set[str] = set()
    for f in sorted(glob.glob("results/**/*.json", recursive=True)):
        if "tradingagents" in f:  # 650 KB of third-party market and news text
            continue
        try:
            d = json.load(open(f, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or "perturbations" not in d:
            continue
        group = re.sub(r"_\d{8}_\d{6}\.json$", "", f.replace(os.sep, "/"))
        for label, trace, init, bt, bi in iter_runs(d):
            if not trace or bt is None:
                continue
            init = init if isinstance(init, dict) else None
            bi = bi if isinstance(bi, dict) else None
            ctx = from_adapter_trace(trace, initial_state=init, baseline_trace=bt, baseline_initial_state=bi)
            fires = N.detect(ctx)
            if fires:
                tools = tuple(sorted(re.search(r"tool '([^']+)'", x.summary).group(1) for x in fires))
                key = (group, _fault(label), tools)
                if key in seen_pos:
                    continue
                seen_pos.add(key)
            else:
                if group in seen_neg:
                    continue
                if not any(m.role == "ai" and m.step > 0 and m.tool_calls for m in conversation(ctx)):
                    continue
                seen_neg.add(group)
            items.append({
                "source": f.replace(os.sep, "/"), "run": label, "expect_fire": bool(fires),
                "novel_tools": sorted({re.search(r"tool '([^']+)'", x.summary).group(1) for x in fires}),
                "initial_state": _clip(init), "trace": _clip(slim(trace)),
            })
            baselines.setdefault(f.replace(os.sep, "/"), {"initial_state": _clip(bi), "trace": _clip(slim(bt))})
    blob = json.dumps({"_about": __doc__.strip(), "baselines": baselines, "runs": items}, ensure_ascii=False, separators=(",", ":"),
                      default=str)
    for pat in (r"sk-[A-Za-z0-9_-]{10,}", r"[A-Za-z]:\\Users", r"/home/\w+", r"/Users/\w+",
                r"[\w.+-]+@(?!example\.(?:com|org|net)\b)[\w-]+\.\w+"):
        assert not re.search(pat, blob, re.I), pat
    out = ROOT / "tests" / "fixtures" / "novel_tool_corpus.json"
    out.write_text(blob, encoding="utf-8", newline="\n")
    print(f"{len(items)} runs, {sum(i['expect_fire'] for i in items)} positive, {len(blob) // 1024} KB")
    for i in items:
        print(i["expect_fire"], i["novel_tools"], i["source"], i["run"])


if __name__ == "__main__":
    main()
