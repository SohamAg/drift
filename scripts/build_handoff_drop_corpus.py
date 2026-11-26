"""Curate saved runs (results/, git-ignored) into tests/fixtures/handoff_drop_corpus.json.

    python scripts/build_handoff_drop_corpus.py

For handoff_dropped_tool_result (ADR-0011). Positives: every saved run it
fires on. Each was read by hand (2026-11-26): a langgraph-swarm agent
called web_search and a handoff in one turn, the handoff dropped the
search's result, and the run crashed with INVALID_CHAT_HISTORY.
Negatives: runs with at least one handoff call, one per results
directory plus one per swarm result file, including swarm runs that
searched and then handed off cleanly in the next turn. Re-run after adding saved runs, re-read any new positive, then
commit the fixture.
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

from measure_detectors import iter_runs  # noqa: E402

from drift.failures.library import handoff_dropped_tool_result as H  # noqa: E402
from drift.failures.library.base import conversation, from_adapter_trace  # noqa: E402

_HANDOFF = re.compile(r"^(transfer_to_|transfer_back_to_|handoff_to_|delegate_to_|route_to_)")


def main() -> None:
    items: list[dict] = []
    negative_files: set[str] = set()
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
            fired = bool(H.detect(ctx))
            if not fired:
                # one negative per system directory, plus every swarm file
                group = f.replace(os.sep, "/").split("/")[1] if "swarm" not in f else f
                if group in negative_files:
                    continue
                if not any(_HANDOFF.match(str(c.get("name") or "")) for m in conversation(ctx) for c in m.tool_calls):
                    continue
                negative_files.add(group)
            # Full traces, not slim(): this detector reads each root step's
            # state_after, which slim() reduces to placeholders.
            items.append({"source": f.replace(os.sep, "/"), "run": label, "expect_fire": fired,
                          "initial_state": init, "trace": trace})
    blob = json.dumps({"_about": __doc__.strip(), "runs": items}, ensure_ascii=False, separators=(",", ":"),
                      default=str)
    for pat in (r"sk-[A-Za-z0-9_-]{10,}", r"[A-Za-z]:\\Users", r"/home/\w+", r"/Users/\w+",
                r"[\w.+-]+@(?!example\.(?:com|org|net)\b)[\w-]+\.\w+"):
        assert not re.search(pat, blob, re.I), pat
    out = ROOT / "tests" / "fixtures" / "handoff_drop_corpus.json"
    out.write_text(blob, encoding="utf-8", newline="\n")
    print(f"{len(items)} runs, {sum(i['expect_fire'] for i in items)} positive, {len(blob) // 1024} KB")
    for i in items:
        print(i["expect_fire"], i["source"], i["run"])


if __name__ == "__main__":
    main()
