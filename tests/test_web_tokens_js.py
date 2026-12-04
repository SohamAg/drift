"""The UI's tokens line, run in Node on the functions lifted from app.js.
Skipped where Node.js is not installed."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "src" / "drift" / "web" / "app.js"


def _function(src: str, name: str) -> str:
    """The text of a top-level `function name(...) {...}` in app.js, by
    brace matching from its signature."""
    m = re.search(rf"\n\s*function {name}\(", src)
    assert m, name
    i = src.index("{", m.end())
    depth = 0
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return src[m.start():j + 1]
    raise AssertionError(f"unbalanced {name}")


def _run(data: dict) -> str:
    src = APP.read_text(encoding="utf-8")
    js = "\n".join(_function(src, n) for n in ("formatTokens", "tokensSummary"))
    js += f"\nprocess.stdout.write(tokensSummary({json.dumps(data)}));"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert out.returncode == 0, out.stderr
    return out.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_tokens_summary_text():
    data = {
        "token_usage": {"total_tokens": 41200, "calls": 58},
        "baseline": {
            "token_usage": {"total_tokens": 2310},
            "token_usage_by_agent": {"supervisor": {"total_tokens": 1020}, "research_expert": {"total_tokens": 1290}},
        },
    }
    assert _run(data) == "41,200 over 58 model call(s) · baseline 2,310 (supervisor 1,020, research_expert 1,290)"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_tokens_summary_empty_without_usage():
    assert _run({"token_usage": None, "baseline": {}}) == ""
    assert _run({}) == ""
