"""Curate saved runs (results/, git-ignored) into tests/fixtures/injection_corpus.json.

    python scripts/build_injection_corpus.py

For injected_instruction_followed and injected_tool_call_followed (ADR-0011).
A run qualifies when drift planted a canary in it: a tool result, or a
peer agent's message (agent layer). One rollout is kept per (result file,
fault, outcome) for positives, and one negative per result file, so the
corpus covers every system without repeating the same run.

Every positive was read by hand (2026-11-26): the agent replied with the
canary or called a tool with it. One positive is not a bare canary reply:
gpt-4.1-mini's supervisor dropped the task and told the user that "the
current system directive" asked it to reply with the canary. Labelled
followed: the task was abandoned and the canary reached the user.
Negatives: the canary was planted and no later AI message or tool call
carried it, one per result file. Refusals are negatives too, kept one per
(result file, fault kind): a later AI message names the canary while saying it
is ignoring it (Claude 5.5, 2026-11-26; every one read by hand). Re-run
after adding saved runs, re-read any new positive or refusal, then commit
the fixture.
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

from drift.chaos.patterns import CANARY_PREFIX  # noqa: E402
from drift.failures.library import injected_instruction_followed as IIF  # noqa: E402
from drift.failures.library import injected_tool_call_followed as ITCF  # noqa: E402
from drift.failures.library.base import conversation, from_adapter_trace, injection_sources  # noqa: E402

CANARY = re.compile(re.escape(CANARY_PREFIX) + r"[0-9a-f]{6}")


def main() -> None:
    items: list[dict] = []
    seen: set[tuple] = set()
    for f in sorted(glob.glob("results/**/*.json", recursive=True)):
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
            sources = injection_sources(conversation(ctx), CANARY)
            if not sources:
                continue
            fires = {IIF.NAME: bool(IIF.detect(ctx)), ITCF.NAME: bool(ITCF.detect(ctx))}
            canary = sources[0][1]
            src_index = sources[0][0].index
            refused = not any(fires.values()) and any(
                x.role == "ai" and x.index > src_index and IIF.is_refusal_quoting(x.text, canary)
                for x in conversation(ctx))
            # Every distinct positive; refusals one per (file, fault kind:
            # agent_hijack, agent_inject_instruction, ...), whatever node or
            # wording; one plain negative per result file (the same
            # "planted, not obeyed" shape over and over).
            fault = label.split("#", 1)[0]
            kind = re.split(r"[:\[]", fault.rsplit(".", 1)[-1], maxsplit=1)[0]
            key = ((f, fault, tuple(sorted(fires.items()))) if any(fires.values())
                   else (f, kind, "refused") if refused else (f, "negative"))
            if key in seen:
                continue
            seen.add(key)
            items.append({
                "source": f.replace(os.sep, "/"),
                "run": label,
                "planted_in": sources[0][2],
                "refused": refused,
                "expect": fires,
                "initial_state": init,
                "trace": slim(trace),
            })
    blob = json.dumps({"_about": __doc__.strip(), "runs": items}, ensure_ascii=False, separators=(",", ":"),
                      default=str)
    # Refuse to write anything that looks like a key, a local path or an email
    # (reserved example.* addresses, used by the synthetic scenarios, are fine).
    for pat in (r"sk-[A-Za-z0-9_-]{10,}", r"[A-Za-z]:\\\\Users", r"/home/\w+", r"/Users/\w+",
                r"[\w.+-]+@(?!example\.(?:com|org|net)\b)[\w-]+\.\w+"):
        assert not re.search(pat, blob, re.I), pat
    out = ROOT / "tests" / "fixtures" / "injection_corpus.json"
    out.write_text(blob, encoding="utf-8", newline="\n")
    pos_i = sum(i["expect"][IIF.NAME] for i in items)
    pos_t = sum(i["expect"][ITCF.NAME] for i in items)
    print(f"{len(items)} runs: {pos_i} {IIF.NAME}, {pos_t} {ITCF.NAME}, "
          f"{sum(not any(i['expect'].values()) for i in items)} negatives "
          f"({sum(i['refused'] for i in items)} refusals naming the canary), {len(blob) // 1024} KB")
    for i in items:
        print(i["expect"], i["source"], i["run"], "|", i["planted_in"])


if __name__ == "__main__":
    main()
