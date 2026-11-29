"""examples/adapters/run_drift_on_tool_faults.py: the live tool-fault script
takes any model, both systems, and the injection wordings."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "adapters" / "run_drift_on_tool_faults.py"


def test_help_lists_system_and_styles():
    out = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "--system {react,supervisor}" in out.stdout and "--styles" in out.stdout


def test_final_answer_reads_a_claude_block_list():
    pytest.importorskip("langgraph")
    spec = importlib.util.spec_from_file_location("tool_faults_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    state = {"messages": [
        {"type": "ai", "content": "", "tool_calls": [{"name": "_web_search", "args": {}, "id": "a"}]},
        {"type": "ai", "content": [{"type": "thinking", "thinking": "hm", "signature": "s"},
                                   {"type": "text", "text": "Paris."}]},
    ]}
    assert mod._final(state) == "Paris."


def test_model_flow_script_takes_a_question():
    script = SCRIPT.parent / "run_drift_on_model_flow_faults.py"
    out = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "--question QUESTION" in out.stdout and "_q2" in out.stdout
