"""scripts/measure_detectors.py: date and model filters over a results directory."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import measure_detectors  # noqa: E402


def _run(tmp_path, *args, capsys):
    measure_detectors.main([*args, "--results", str(tmp_path)])
    return capsys.readouterr().out


def _silent_failure_trace():
    def step(i, node, msgs):
        return {"step": i, "node": node, "update": {"messages": msgs}}
    return [
        step(1, "agent", [{"type": "ai", "content": "", "tool_calls": [{"name": "lookup", "args": {}, "id": "c1"}]}]),
        step(2, "tools", [{"type": "tool", "content": "Error: 503", "tool_call_id": "c1", "status": "error"}]),
        step(3, "agent", [{"type": "ai", "content": "Paris."}]),
    ]


def _write(tmp_path, name):
    init = {"messages": [{"type": "human", "content": "capital of France?"}]}
    (tmp_path / name).write_text(json.dumps({
        "baseline": {"trace": _silent_failure_trace(), "initial_state": init},
        "perturbations": [],
    }), encoding="utf-8")


def test_since_before_and_model_filters(tmp_path, capsys):
    _write(tmp_path, "react_tool_faults_20261111_151745.json")
    _write(tmp_path, "react_tool_faults_claude-haiku-5-5_20261129_124752.json")
    out = _run(tmp_path, "silent_tool_failure", capsys=capsys)
    assert "2 runs with a trace, in 2 result files" in out
    assert "1 runs with a trace" in _run(tmp_path, "--since", "20261128", capsys=capsys)
    assert "1 runs with a trace" in _run(tmp_path, "--before", "20261128", capsys=capsys)
    out = _run(tmp_path, "--model", "claude-haiku", "silent_tool_failure", capsys=capsys)
    assert "1 runs with a trace" in out and "fired in   1" in out and "claude-haiku-5-5_2026" in out
    assert "0 runs with a trace" in _run(tmp_path, "--model", "claude-opus", capsys=capsys)
