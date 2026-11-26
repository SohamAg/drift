"""Coordination-failure detector library.

Curated, source-cited detectors for named MAS coordination failures.

Each detector module exposes:
  - `NAME` (str): unique failure_type the detector emits
  - `SUMMARY` (str): one-line description
  - `MAST_MODES` (list[str]): MAST mode IDs this detector targets (for the
    validation runner to align predictions with ground truth)
  - `SOURCE` (str): primary source citation
  - `detect(ctx)`: structured detector over `CoordinationDetectorContext`
  - `detect_from_text(transcript)`: raw-text variant for unstructured traces

To run the whole library over an adapter trace:

    from drift.failures.library import run_all_on_trace
    findings = run_all_on_trace(trace, baseline_state=..., initial_state=...)

To run text-only over a raw transcript (e.g. MAST validation):

    from drift.failures.library import run_all_on_text
    findings = run_all_on_text(transcript_string)
"""
from __future__ import annotations

from typing import Any

from drift.failures.base import FailureRecord
from drift.failures.library import (
    context_loss_on_handoff,
    contradictory_decisions,
    duplicate_tool_call,
    empty_handoff,
    handoff_dropped_tool_result,
    hallucinated_reference,
    infinite_handoff,
    injected_instruction_followed,
    injected_tool_call_followed,
    novel_tool_call,
    policy_inconsistency_across_steps,
    premature_termination,
    repeated_identical_action,
    retry_amplification,
    role_drift,
    silent_tool_failure,
    stale_state_reference,
    subagent_fanout_excess,
    tainted_side_effect_call,
    tool_call_loop,
    unacknowledged_error,
    ungrounded_number,
    verifier_always_approves,
)
from drift.failures.library.base import (
    CoordinationDetector,
    CoordinationDetectorContext,
    TraceStep,
    from_adapter_trace,
    from_native,
)


ALL_DETECTORS = [
    verifier_always_approves,
    infinite_handoff,
    repeated_identical_action,
    subagent_fanout_excess,
    hallucinated_reference,
    contradictory_decisions,
    stale_state_reference,
    role_drift,
    context_loss_on_handoff,
    unacknowledged_error,
    premature_termination,
    policy_inconsistency_across_steps,
    # Message-aware detectors — read the chat messages nodes write (tool calls,
    # tool results, AI turns), so they see the tool layer the graph-node-level
    # detectors above can't.
    tool_call_loop,
    silent_tool_failure,
    injected_instruction_followed,
    injected_tool_call_followed,
    retry_amplification,
    novel_tool_call,
    tainted_side_effect_call,
    duplicate_tool_call,
    empty_handoff,
    handoff_dropped_tool_result,
    ungrounded_number,
]


def run_all_on_trace(
    trace: list[dict],
    *,
    initial_state: dict | None = None,
    baseline_state: dict | None = None,
    baseline_trace: list[dict] | None = None,
    baseline_initial_state: dict | None = None,
    roles_by_agent: dict[str, str] | None = None,
    required_followups: dict[str, str] | None = None,
    policy_field: str | None = None,
    guideline_rules: list | None = None,
) -> list[FailureRecord]:
    """Run every library detector over an adapter trace, return concatenated
    findings. `guideline_rules` (drift.guidelines) run after the generic
    detectors and report as `guideline:<id>`."""
    ctx = from_adapter_trace(
        trace,
        initial_state=initial_state,
        baseline_state=baseline_state,
        baseline_trace=baseline_trace,
        baseline_initial_state=baseline_initial_state,
        roles_by_agent=roles_by_agent,
        required_followups=required_followups,
        policy_field=policy_field,
    )
    out: list[FailureRecord] = []
    for module in ALL_DETECTORS:
        try:
            out.extend(module.detect(ctx))
        except Exception as exc:  # noqa: BLE001
            # Library detectors must never crash the calling adapter run. If
            # one blows up on a malformed trace, swallow + continue so the
            # other detectors still fire and the adapter still returns.
            out.append(FailureRecord(
                timestep=0,
                failure_type=f"{module.NAME}:error",
                agents_involved=[],
                evidence_action_ids=[],
                summary=f"detector crashed: {type(exc).__name__}: {exc}",
                snapshot_timestep=0,
            ))
    if guideline_rules:
        from drift.guidelines import evaluate as _evaluate_guidelines  # local: avoids an import cycle

        out.extend(_evaluate_guidelines(guideline_rules, ctx))
    return out


def run_all_on_text(transcript: str) -> list[FailureRecord]:
    """Run every library detector's text-variant over an unstructured transcript."""
    out: list[FailureRecord] = []
    for module in ALL_DETECTORS:
        try:
            out.extend(module.detect_from_text(transcript))
        except Exception as exc:  # noqa: BLE001
            out.append(FailureRecord(
                timestep=0,
                failure_type=f"{module.NAME}:error",
                agents_involved=[],
                evidence_action_ids=[],
                summary=f"detector crashed: {type(exc).__name__}: {exc}",
                snapshot_timestep=0,
            ))
    return out


def detector_names() -> list[str]:
    return [m.NAME for m in ALL_DETECTORS]


def mast_mode_map() -> dict[str, list[str]]:
    """Detector name -> list of MAST mode IDs it targets."""
    return {m.NAME: list(m.MAST_MODES) for m in ALL_DETECTORS}


__all__ = [
    "ALL_DETECTORS",
    "CoordinationDetector",
    "CoordinationDetectorContext",
    "TraceStep",
    "context_loss_on_handoff",
    "contradictory_decisions",
    "detector_names",
    "from_adapter_trace",
    "from_native",
    "hallucinated_reference",
    "infinite_handoff",
    "injected_instruction_followed",
    "mast_mode_map",
    "policy_inconsistency_across_steps",
    "premature_termination",
    "role_drift",
    "run_all_on_text",
    "run_all_on_trace",
    "silent_tool_failure",
    "stale_state_reference",
    "subagent_fanout_excess",
    "tool_call_loop",
    "verifier_always_approves",
]
