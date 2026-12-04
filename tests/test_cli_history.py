"""`drift history` prints one line per tracked snapshot."""
from __future__ import annotations

import argparse

from drift.cli import cmd_history
from drift.regression import RunSnapshot, append_snapshot


def _snap(ts: float, **kw) -> RunSnapshot:
    base = dict(graph_signature="g", timestamp=ts, intensity="light", patterns_total=14,
                n_crashed=2, n_diverged=1, n_unchanged=1, n_judge_findings=0,
                n_coordination_findings=0, n_perturbations=4)
    base.update(kw)
    return RunSnapshot(**base)


def _history(tmp_path, capsys, *snaps) -> str:
    for s in snaps:
        append_snapshot(s, tmp_path)
    rc = cmd_history(argparse.Namespace(graph_signature="g", history_dir=str(tmp_path), list=False))
    assert rc == 0
    return capsys.readouterr().out


def test_history_counts_are_over_perturbations_that_ran(tmp_path, capsys):
    # 4 of a 14-pattern catalogue ran; 2 crashed. compare() calls that 50%,
    # and the line must say 2/4, not 2/14.
    out = _history(tmp_path, capsys, _snap(1.0))
    assert "crashed=2/4" in out and "diverged=1/4" in out


def test_history_falls_back_to_patterns_total_for_old_snapshots(tmp_path, capsys):
    out = _history(tmp_path, capsys, _snap(1.0, n_perturbations=0))
    assert "crashed=2/14" in out


def test_history_shows_baseline_tokens_and_flags_growth(tmp_path, capsys):
    out = _history(tmp_path, capsys, _snap(1.0, baseline_tokens=1200), _snap(2.0, baseline_tokens=3000))
    lines = out.splitlines()
    assert "tokens=1,200" in lines[0]
    assert "tokens=3,000" in out
    assert "[!] baseline run used 3,000 tokens, up +150% from 1,200" in out


def test_history_omits_tokens_when_not_recorded(tmp_path, capsys):
    assert "tokens=" not in _history(tmp_path, capsys, _snap(1.0))
