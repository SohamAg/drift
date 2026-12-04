"""Regression tracking — diff one drift_test run against the same graph's history.

Drift today answers "is this graph robust right now" (one-shot). This module
adds the over-time question: "did the LAST change make it worse" — the thing
flagged in FUTURE_DIRECTIONS.md as the single highest-value missing piece,
because it's what actually catches "I tweaked a prompt and broke something
subtle" instead of requiring the user to notice on their own.

Each `drift_test` / `drift_test_async` call can be condensed into a
`RunSnapshot` (small, comparable stats — never the full trace, so history
accumulates cheaply across hundreds of runs) and appended to a per-graph
JSONL history file. `compare()` diffs the newest snapshot against the most
recent prior one and flags what moved: new coordination-finding types,
finding types that stopped firing, crash/divergence rate deltas, and
perturbation runtime deltas.

Deliberately NOT built here (out of scope for this pass):
  - cross-run caching / skip-unchanged (FUTURE_DIRECTIONS calls this a
    separate "side effect" win, not the regression signal itself)

Token usage (added 2026-12-04): snapshots record the baseline run's total
tokens and the mean tokens per perturbation rollout, and compare() flags
the baseline growing by more than TOKEN_REGRESSION_THRESHOLD_PCT and at
least TOKEN_REGRESSION_MIN_DELTA tokens. The baseline is the comparison
because it is the same input every time; a perturbed run's tokens depend
on what the fault did.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_HISTORY_DIR = Path("results") / "_history"

# Thresholds below which a rate/duration change is noise, not signal. Chosen
# to be well above single-run jitter (one more/fewer crash out of ~10-25
# perturbations is a few percentage points) without requiring calibration.
CRASH_RATE_REGRESSION_THRESHOLD = 0.05
DIVERGE_RATE_REGRESSION_THRESHOLD = 0.10
DURATION_REGRESSION_THRESHOLD_PCT = 0.50
# ...and the mean must also have grown by at least this many seconds. On a
# deterministic graph a perturbation takes a few milliseconds, where
# scheduler jitter alone is +200% between identical runs (seen: +237%,
# +281%, +296% on ticket_triage, failing the "second run doesn't regress"
# test ~1 run in 3). A relative threshold alone measures the OS, not the graph.
DURATION_REGRESSION_MIN_DELTA_S = 0.5

# The same input to the same model varies in output length from run to
# run; +50% and at least 500 tokens is well above that and still catches
# "the prompt edit doubled what the researcher sends the model".
TOKEN_REGRESSION_THRESHOLD_PCT = 0.50
TOKEN_REGRESSION_MIN_DELTA = 500


@dataclass
class RunSnapshot:
    """Condensed, JSON-serializable stats from one AdapterResult.

    `graph_signature` is caller-supplied and must be stable across runs of
    "the same graph" for history to mean anything — e.g. the bundled
    `graph_name` ("ticket_triage") or `"{module}.{build_fn}"` for an
    imported graph. Different signatures never get compared against each
    other.
    """

    graph_signature: str
    timestamp: float
    intensity: str
    patterns_total: int
    n_crashed: int
    n_diverged: int
    n_unchanged: int
    n_judge_findings: int
    n_coordination_findings: int
    coordination_finding_types: dict[str, int] = field(default_factory=dict)
    judge_calls_used: int = 0
    baseline_duration_s: float = 0.0
    mean_perturbation_duration_s: float = 0.0
    baseline_crashed: bool = False
    # Added 2026-11-09. Older snapshots lack these; from_json leaves the
    # defaults, and compare() falls back to patterns_total for rates.
    n_perturbations: int = 0          # perturbations actually RUN (≤ patterns_total)
    perturbation_rollouts: int = 1    # runs per perturbed input
    n_intermittent: int = 0           # perturbations whose rollouts disagreed
    # Added 2026-12-04. 0 means "not recorded" (an older snapshot, or a
    # graph whose runs carry no usage), and compare() skips the check.
    baseline_tokens: int = 0
    mean_perturbation_tokens: float = 0.0
    # agent -> the baseline's total tokens for that agent (sub-agent name,
    # else node). Empty when not recorded.
    baseline_tokens_by_agent: dict[str, int] = field(default_factory=dict)

    @property
    def rate_denominator(self) -> int:
        """Crash / divergence rates are over the perturbations that ran, not
        the schema's pattern catalogue — with max_perturbations=4 on a
        14-pattern schema the old denominator made 2 crashes read as 14%
        instead of 50%. Falls back to patterns_total for old snapshots."""
        return self.n_perturbations or self.patterns_total

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "RunSnapshot":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def _ran(fault_fired: Any) -> bool:
    """A model / control-flow fault reported not applied (fault_fired False)
    never ran: it is neither a crash, a divergence nor a graph that coped,
    and its ~0s duration would drag the mean runtime down. Snapshots count
    only perturbations that ran."""
    return fault_fired is not False


def _usage(trace: Any) -> dict | None:
    from drift.adapters.usage import run_usage

    return run_usage(trace if isinstance(trace, list) else None)


def _shaped_usage(run: Any) -> dict | None:
    """A shaped run's usage: its `token_usage` key, else summed from its
    trace (files written before the key existed)."""
    if not isinstance(run, dict):
        return None
    u = run.get("token_usage")
    return u if isinstance(u, dict) else _usage(run.get("trace"))


def _by_agent(trace: Any) -> dict[str, int]:
    from drift.adapters.usage import usage_by_agent

    return {a: _total(u) for a, u in usage_by_agent(trace if isinstance(trace, list) else None).items()}


def _total(usage: dict | None) -> int:
    return int((usage or {}).get("total_tokens") or 0)


def _rollouts_of(p: Any) -> list:
    rollouts = getattr(p, "all_rollouts", None)
    return list(rollouts()) if callable(rollouts) else [p]


def _mean_tokens(runs: list, usage_of: Any) -> float:
    """Mean total tokens over the runs that recorded any; 0.0 if none did."""
    totals = [_total(u) for u in map(usage_of, runs) if u]
    return (sum(totals) / len(totals)) if totals else 0.0


def snapshot_from_result(result: Any, graph_signature: str) -> RunSnapshot:
    """Build a RunSnapshot from an AdapterResult (duck-typed — any object
    exposing the same attributes/properties works, so tests don't need the
    real dataclass)."""
    finding_types: Counter[str] = Counter()
    for f in result.baseline.coordination_findings:
        finding_types[f.get("failure_type", "unknown")] += 1
    applied = [p for p in result.perturbations if _ran(getattr(p, "fault_fired", None))]
    # lost to the model provider: neither a crash nor a run (ADR-0016)
    ran = [p for p in applied if not getattr(p, "inconclusive", False)]
    for p in ran:
        for f in p.coordination_findings:
            finding_types[f.get("failure_type", "unknown")] += 1

    durations = [p.duration_s for p in ran]
    mean_duration = sum(durations) / len(durations) if durations else 0.0
    # a fault that was not applied never crashed or diverged: it sits in
    # result.n_unchanged, so take it out of there
    n_not_applied = len(result.perturbations) - len(applied)

    return RunSnapshot(
        graph_signature=graph_signature,
        timestamp=time.time(),
        intensity=result.intensity,
        patterns_total=result.patterns_total,
        n_crashed=result.n_crashed,
        n_diverged=result.n_diverged,
        n_unchanged=max(0, result.n_unchanged - n_not_applied),
        n_judge_findings=result.n_judge_findings,
        n_coordination_findings=result.n_coordination_findings,
        coordination_finding_types=dict(finding_types),
        judge_calls_used=result.judge_calls_used,
        baseline_duration_s=result.baseline.duration_s,
        mean_perturbation_duration_s=mean_duration,
        baseline_crashed=result.baseline.crashed,
        n_perturbations=len(ran),
        perturbation_rollouts=int(getattr(result, "perturbation_rollouts", 1) or 1),
        n_intermittent=int(getattr(result, "n_intermittent", 0) or 0),
        baseline_tokens=_total(_usage(getattr(result.baseline, "trace", None))),
        baseline_tokens_by_agent=_by_agent(getattr(result.baseline, "trace", None)),
        mean_perturbation_tokens=_mean_tokens(
            [r for p in ran for r in _rollouts_of(p)], lambda r: _usage(getattr(r, "trace", None))
        ),
    )


def snapshot_from_shaped(shaped: dict[str, Any], graph_signature: str | None = None,
                         timestamp: float | None = None) -> RunSnapshot:
    """RunSnapshot from a shaped result dict (`drift run --json`, the web UI's
    saved runs) — what `drift gate --against previous.json` compares. Counts
    are recomputed from the perturbation list so hand-trimmed or older files
    still compare on the same footing."""
    from drift.gate import is_inconclusive

    perts = [p for p in shaped.get("perturbations") or []
             if _ran(p.get("fault_fired")) and not is_inconclusive(p)]
    base = dict(shaped.get("baseline") or {})
    finding_types: Counter[str] = Counter()
    for f in base.get("coordination_findings") or []:
        finding_types[f.get("failure_type", "unknown")] += 1
    for p in perts:
        for f in p.get("coordination_findings") or []:
            finding_types[f.get("failure_type", "unknown")] += 1
    durations = [float(p.get("duration_s") or 0.0) for p in perts]
    n_crashed = sum(1 for p in perts if p.get("crashed"))
    n_diverged = sum(1 for p in perts if p.get("diverged") and not p.get("crashed"))
    return RunSnapshot(
        graph_signature=graph_signature or str(shaped.get("graph_name") or "graph"),
        timestamp=time.time() if timestamp is None else timestamp,
        intensity=str(shaped.get("intensity") or ""),
        patterns_total=int(shaped.get("patterns_total") or len(perts)),
        n_crashed=n_crashed,
        n_diverged=n_diverged,
        n_unchanged=len(perts) - n_crashed - n_diverged,
        n_judge_findings=int(shaped.get("n_judge_findings") or 0),
        n_coordination_findings=sum(finding_types.values()),
        coordination_finding_types=dict(finding_types),
        judge_calls_used=int(shaped.get("judge_calls_used") or 0),
        baseline_duration_s=float(base.get("duration_s") or 0.0),
        mean_perturbation_duration_s=(sum(durations) / len(durations)) if durations else 0.0,
        baseline_crashed=bool(base.get("crashed")),
        n_perturbations=len(perts),
        perturbation_rollouts=int(shaped.get("perturbation_rollouts") or 1),
        n_intermittent=sum(1 for p in perts if p.get("is_intermittent")),
        baseline_tokens=_total(_shaped_usage(base)),
        baseline_tokens_by_agent=(
            {a: _total(u) for a, u in base["token_usage_by_agent"].items()}
            if isinstance(base.get("token_usage_by_agent"), dict) else _by_agent(base.get("trace"))
        ),
        mean_perturbation_tokens=_mean_tokens(
            [r for p in perts for r in [p, *(p.get("rollouts") or [])]], _shaped_usage,
        ),
    )


def _history_path(graph_signature: str, history_dir: Path = DEFAULT_HISTORY_DIR) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", graph_signature).strip("_") or "graph"
    return Path(history_dir) / f"{safe}.jsonl"


def load_history(
    graph_signature: str, history_dir: Path = DEFAULT_HISTORY_DIR
) -> list[RunSnapshot]:
    """All past snapshots for this graph, oldest first. Empty if never run before."""
    path = _history_path(graph_signature, history_dir)
    if not path.exists():
        return []
    out: list[RunSnapshot] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(RunSnapshot.from_json(json.loads(line)))
        except (json.JSONDecodeError, TypeError):
            continue
    out.sort(key=lambda s: s.timestamp)
    return out


def append_snapshot(snapshot: RunSnapshot, history_dir: Path = DEFAULT_HISTORY_DIR) -> Path:
    """Append one snapshot to its graph's history file. Append-only — history
    is never rewritten or pruned, since each line is a few hundred bytes and
    the comparison only ever needs the most recent prior entry."""
    path = _history_path(snapshot.graph_signature, history_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(snapshot.to_json(), default=str) + "\n")
    return path


@dataclass
class RegressionFlag:
    severity: str  # "crash" | "regression" | "info"
    summary: str


@dataclass
class RegressionReport:
    has_previous: bool
    previous_timestamp: float | None
    new_finding_types: list[str] = field(default_factory=list)
    resolved_finding_types: list[str] = field(default_factory=list)
    crash_rate_delta: float = 0.0
    diverge_rate_delta: float = 0.0
    judge_calls_delta: int = 0
    duration_delta_pct: float | None = None
    baseline_tokens_delta_pct: float | None = None
    flags: list[RegressionFlag] = field(default_factory=list)

    @property
    def is_regression(self) -> bool:
        return any(f.severity in ("crash", "regression") for f in self.flags)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["is_regression"] = self.is_regression
        return d


def compare(current: RunSnapshot, history: list[RunSnapshot]) -> RegressionReport:
    """Diff `current` against the most recent snapshot in `history` that's
    older than it. `history` should be the snapshots loaded BEFORE appending
    `current` — callers append after comparing so `current` never ends up
    comparing against itself."""
    prior = [s for s in history if s.timestamp < current.timestamp]
    if not prior:
        return RegressionReport(has_previous=False, previous_timestamp=None)
    previous = max(prior, key=lambda s: s.timestamp)

    cur_types = set(current.coordination_finding_types)
    prev_types = set(previous.coordination_finding_types)
    new_types = sorted(cur_types - prev_types)
    resolved_types = sorted(prev_types - cur_types)

    def _rate(n: int, total: int) -> float:
        return (n / total) if total else 0.0

    crash_delta = _rate(current.n_crashed, current.rate_denominator) - _rate(
        previous.n_crashed, previous.rate_denominator
    )
    diverge_delta = _rate(current.n_diverged, current.rate_denominator) - _rate(
        previous.n_diverged, previous.rate_denominator
    )
    judge_delta = current.judge_calls_used - previous.judge_calls_used

    duration_pct: float | None = None
    if previous.mean_perturbation_duration_s > 0:
        duration_pct = (
            current.mean_perturbation_duration_s - previous.mean_perturbation_duration_s
        ) / previous.mean_perturbation_duration_s

    flags: list[RegressionFlag] = []
    if current.baseline_crashed and not previous.baseline_crashed:
        flags.append(RegressionFlag("crash", "baseline now crashes — it didn't on the last run"))
    for t in new_types:
        flags.append(RegressionFlag("regression", f"new coordination finding type: {t}"))
    for t in resolved_types:
        flags.append(RegressionFlag("info", f"coordination finding type no longer firing: {t}"))
    if crash_delta > CRASH_RATE_REGRESSION_THRESHOLD:
        flags.append(RegressionFlag("regression", f"crash rate up {crash_delta:+.0%} vs last run"))
    if diverge_delta > DIVERGE_RATE_REGRESSION_THRESHOLD:
        flags.append(
            RegressionFlag("regression", f"divergence rate up {diverge_delta:+.0%} vs last run")
        )
    duration_delta_s = current.mean_perturbation_duration_s - previous.mean_perturbation_duration_s
    if (duration_pct is not None and duration_pct > DURATION_REGRESSION_THRESHOLD_PCT
            and duration_delta_s >= DURATION_REGRESSION_MIN_DELTA_S):
        flags.append(
            RegressionFlag(
                "regression", f"mean perturbation runtime up {duration_pct:+.0%} vs last run"
            )
        )
    tokens_pct: float | None = None
    if previous.baseline_tokens and current.baseline_tokens:
        tokens_pct = (current.baseline_tokens - previous.baseline_tokens) / previous.baseline_tokens
        grew = current.baseline_tokens - previous.baseline_tokens
        if tokens_pct > TOKEN_REGRESSION_THRESHOLD_PCT and grew >= TOKEN_REGRESSION_MIN_DELTA:
            flags.append(
                RegressionFlag(
                    "regression",
                    f"baseline run used {current.baseline_tokens:,} tokens, up {tokens_pct:+.0%} "
                    f"from {previous.baseline_tokens:,} on the last run",
                )
            )
    # Per agent: the whole baseline can stay under the threshold while one
    # agent's share doubles (a prompt edit on the researcher hidden by a
    # supervisor that got cheaper). Same thresholds, per agent seen in both.
    whole_flagged = any("baseline run used" in f.summary for f in flags)
    for agent in sorted(set(current.baseline_tokens_by_agent) & set(previous.baseline_tokens_by_agent)):
        now, before = current.baseline_tokens_by_agent[agent], previous.baseline_tokens_by_agent[agent]
        if not before:
            continue
        pct = (now - before) / before
        if pct > TOKEN_REGRESSION_THRESHOLD_PCT and now - before >= TOKEN_REGRESSION_MIN_DELTA:
            flags.append(
                RegressionFlag(
                    "info" if whole_flagged else "regression",
                    f"agent {agent!r} used {now:,} tokens in the baseline, up {pct:+.0%} from {before:,}",
                )
            )
    if current.perturbation_rollouts > 1 and current.n_intermittent > previous.n_intermittent:
        flags.append(
            RegressionFlag(
                "regression",
                f"{current.n_intermittent} perturbation(s) now give different outcomes across "
                f"{current.perturbation_rollouts} rollouts (was {previous.n_intermittent})",
            )
        )
    if current.perturbation_rollouts != previous.perturbation_rollouts and previous.perturbation_rollouts:
        flags.append(
            RegressionFlag(
                "info",
                f"rollouts per perturbation changed {previous.perturbation_rollouts} → "
                f"{current.perturbation_rollouts}; rates are per perturbation either way",
            )
        )

    return RegressionReport(
        has_previous=True,
        previous_timestamp=previous.timestamp,
        new_finding_types=new_types,
        resolved_finding_types=resolved_types,
        crash_rate_delta=crash_delta,
        diverge_rate_delta=diverge_delta,
        judge_calls_delta=judge_delta,
        duration_delta_pct=duration_pct,
        baseline_tokens_delta_pct=tokens_pct,
        flags=flags,
    )


def track(
    result: Any, graph_signature: str, history_dir: Path = DEFAULT_HISTORY_DIR
) -> RegressionReport:
    """One-call convenience: load history, compare, append the new snapshot,
    return the report. Call once per drift_test call you want tracked."""
    history = load_history(graph_signature, history_dir)
    current = snapshot_from_result(result, graph_signature)
    report = compare(current, history)
    append_snapshot(current, history_dir)
    return report
