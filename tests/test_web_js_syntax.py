"""The web UI's scripts must parse. On 2026-11-26 a label with an apostrophe
inside a single-quoted string ('Crash · another agent's thinking block')
made app.js a syntax error, so the dashboard loaded no script at all, and no
Python test noticed. Skipped where Node.js is not installed."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "src" / "drift" / "web"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("script", sorted(WEB.glob("*.js")), ids=lambda p: p.name)
def test_web_script_parses(script):
    out = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
