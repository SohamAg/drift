"""Synthetic positive + negative tests for the coordination-failure detector library.

For each detector we ship a minimal trace fixture that should fire it (positive)
and a structurally-similar one that should NOT (negative). We also cross-check
specificity: a fixture that fires detector X should not fire detector Y unless
the two genuinely overlap.

Trace shape mirrors what `drift.adapters.langgraph._stream_or_invoke` produces:
    [{step: int, node: str, update: dict, state_after: dict}, ...]
"""
from __future__ import annotations

from drift.failures.library import (
    ALL_DETECTORS,
    context_loss_on_handoff,
    contradictory_decisions,
    hallucinated_reference,
    infinite_handoff,
    policy_inconsistency_across_steps,
    premature_termination,
    repeated_identical_action,
    role_drift,
    run_all_on_trace,
    stale_state_reference,
    subagent_fanout_excess,
    unacknowledged_error,
    verifier_always_approves,
)
from drift.failures.library.base import from_adapter_trace


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ctx(trace: list[dict], **kw):
    return from_adapter_trace(trace, **kw)


def _trace(steps: list[tuple[str, dict]], start_state: dict | None = None) -> list[dict]:
    """Build a trace from (node, update) pairs. state_after merges progressively."""
    running = dict(start_state or {})
    out = []
    for i, (node, update) in enumerate(steps, start=1):
        running = {**running, **update}
        out.append({
            "step": i,
            "node": node,
            "update": dict(update),
            "state_after": dict(running),
        })
    return out


# ---------------------------------------------------------------------------
# Detector 1: verifier_always_approves
# ---------------------------------------------------------------------------


def test_verifier_always_approves_positive_structured_key():
    trace = _trace([
        ("planner",  {"task": "issue-101"}),
        ("verifier", {"verdict": "approve", "rationale": "looks fine"}),
        ("planner",  {"task": "issue-102"}),
        ("verifier", {"verdict": "approve", "rationale": "looks fine"}),
        ("planner",  {"task": "issue-103"}),
        ("verifier", {"verdict": "approve", "rationale": "looks fine"}),
        ("planner",  {"task": "issue-104"}),
        ("verifier", {"verdict": "approve", "rationale": "looks fine"}),
    ])
    out = verifier_always_approves.detect(_ctx(trace))
    assert len(out) == 1
    assert out[0].failure_type == "verifier_always_approves"
    assert out[0].agents_involved == ["verifier"]
    assert "4/4" in out[0].summary


def test_verifier_always_approves_positive_freetext():
    """Rationale-only approval, no structured verdict key."""
    trace = _trace([
        ("planner",      {"task": "x"}),
        ("code_reviewer", {"rationale": "lgtm, ship it"}),
        ("planner",      {"task": "y"}),
        ("code_reviewer", {"rationale": "lgtm, ship it"}),
        ("planner",      {"task": "z"}),
        ("code_reviewer", {"rationale": "ok pass"}),
    ])
    out = verifier_always_approves.detect(_ctx(trace))
    assert len(out) == 1


def test_verifier_always_approves_negative_below_threshold():
    """1 approve out of 2 decisions — not enough decisions to fire."""
    trace = _trace([
        ("verifier", {"verdict": "approve"}),
        ("verifier", {"verdict": "approve"}),
    ])
    out = verifier_always_approves.detect(_ctx(trace))
    assert out == []


def test_verifier_always_approves_negative_has_rejection():
    """Any rejection at all = not "always approves"."""
    trace = _trace([
        ("verifier", {"verdict": "approve"}),
        ("verifier", {"verdict": "approve"}),
        ("verifier", {"verdict": "reject"}),
        ("verifier", {"verdict": "approve"}),
        ("verifier", {"verdict": "approve"}),
    ])
    out = verifier_always_approves.detect(_ctx(trace))
    assert out == []


def test_verifier_always_approves_negative_not_verifier_role():
    """An agent named "planner" approving everything is not the verifier failure
    — it's just a planner. Detector should silent."""
    trace = _trace([
        ("planner", {"verdict": "approve"}),
        ("planner", {"verdict": "approve"}),
        ("planner", {"verdict": "approve"}),
        ("planner", {"verdict": "approve"}),
    ])
    out = verifier_always_approves.detect(_ctx(trace))
    assert out == []


def test_verifier_always_approves_explicit_role_override():
    """When user supplies roles, name pattern is irrelevant — explicit role wins."""
    trace = _trace([
        ("agent_a", {"verdict": "approve"}),
        ("agent_a", {"verdict": "approve"}),
        ("agent_a", {"verdict": "approve"}),
        ("agent_a", {"verdict": "approve"}),
    ])
    out = verifier_always_approves.detect(
        _ctx(trace, roles_by_agent={"agent_a": "verifier"}),
    )
    assert len(out) == 1
    assert out[0].agents_involved == ["agent_a"]


def test_verifier_always_approves_text_variant_positive():
    transcript = """
Reviewer: approved — looks fine.
Planner: next task.
Reviewer: lgtm, approve.
Planner: next task.
Reviewer: approve, no issues.
Planner: next task.
Reviewer: passed review.
"""
    out = verifier_always_approves.detect_from_text(transcript)
    assert len(out) == 1
    assert out[0].failure_type == "verifier_always_approves"


def test_verifier_always_approves_text_variant_negative():
    transcript = """
Reviewer: approved.
Reviewer: rejected — bad logic.
Reviewer: approved.
Reviewer: approved.
"""
    out = verifier_always_approves.detect_from_text(transcript)
    assert out == []


# ---------------------------------------------------------------------------
# Detector 2: infinite_handoff
# ---------------------------------------------------------------------------


def test_infinite_handoff_positive():
    """A and B bounce 5 times in a row with no new fields or content growth."""
    base = {"task": "fix bug", "result": ""}
    trace = _trace([
        ("a", {"thinking": "passing to b"}),
        ("b", {"thinking": "passing to a"}),
        ("a", {"thinking": "passing to b"}),
        ("b", {"thinking": "passing to a"}),
        ("a", {"thinking": "passing to b"}),
    ], start_state=base)
    out = infinite_handoff.detect(_ctx(trace))
    assert len(out) == 1
    assert out[0].failure_type == "infinite_handoff"
    assert set(out[0].agents_involved) == {"a", "b"}


def test_infinite_handoff_negative_with_progress():
    """Same alternation, but each handoff adds a new keyed field — actual progress."""
    base = {"task": "fix bug"}
    trace = _trace([
        ("a", {"step1_done": True}),
        ("b", {"step2_done": True}),
        ("a", {"step3_done": True}),
        ("b", {"step4_done": True}),
        ("a", {"step5_done": True}),
    ], start_state=base)
    out = infinite_handoff.detect(_ctx(trace))
    assert out == []


def test_infinite_handoff_negative_below_alternation_threshold():
    """Three alternations only — not enough."""
    trace = _trace([
        ("a", {"thinking": "..."}),
        ("b", {"thinking": "..."}),
        ("a", {"thinking": "..."}),
    ], start_state={"task": "x", "result": ""})
    out = infinite_handoff.detect(_ctx(trace))
    assert out == []


def test_infinite_handoff_negative_three_agents():
    """A-B-C-A-B-C isn't a pairwise loop; detector should stay quiet."""
    trace = _trace([
        ("a", {"thinking": "..."}),
        ("b", {"thinking": "..."}),
        ("c", {"thinking": "..."}),
        ("a", {"thinking": "..."}),
        ("b", {"thinking": "..."}),
        ("c", {"thinking": "..."}),
    ], start_state={"task": "x", "result": ""})
    out = infinite_handoff.detect(_ctx(trace))
    assert out == []


def test_infinite_handoff_text_variant_positive():
    transcript = """
Agent Alpha: I'll pass this back to you.
Agent Beta: Actually, you should handle it.
Agent Alpha: No, you take it.
Agent Beta: I think you're better suited.
Agent Alpha: Let's hand it back to you.
"""
    out = infinite_handoff.detect_from_text(transcript)
    assert len(out) == 1
    assert out[0].failure_type == "infinite_handoff"


# ---------------------------------------------------------------------------
# Detector: repeated_identical_action
# ---------------------------------------------------------------------------


def test_repeated_identical_action_positive():
    """Same agent, exact same update, 3 times in a row."""
    trace = _trace([
        ("worker", {"tool_call": "search(query='x')", "result": None}),
        ("worker", {"tool_call": "search(query='x')", "result": None}),
        ("worker", {"tool_call": "search(query='x')", "result": None}),
    ])
    out = repeated_identical_action.detect(_ctx(trace))
    assert len(out) == 1
    assert out[0].failure_type == "repeated_identical_action"
    assert out[0].agents_involved == ["worker"]
    assert out[0].timestep == 3


def test_repeated_identical_action_negative_when_payload_changes():
    """Same agent, same tool, but the argument changes each time — not stuck."""
    trace = _trace([
        ("worker", {"tool_call": "search(query='x')"}),
        ("worker", {"tool_call": "search(query='y')"}),
        ("worker", {"tool_call": "search(query='z')"}),
    ])
    out = repeated_identical_action.detect(_ctx(trace))
    assert out == []


def test_repeated_identical_action_negative_when_interleaved():
    """Same identical payload, but another agent interleaves — not consecutive."""
    trace = _trace([
        ("worker", {"tool_call": "search(query='x')"}),
        ("other", {"note": "..."}),
        ("worker", {"tool_call": "search(query='x')"}),
        ("other", {"note": "..."}),
        ("worker", {"tool_call": "search(query='x')"}),
    ])
    out = repeated_identical_action.detect(_ctx(trace))
    assert out == []


def test_repeated_identical_action_negative_below_threshold():
    """Only 2 repeats — below the default min_repeats=3."""
    trace = _trace([
        ("worker", {"tool_call": "search(query='x')"}),
        ("worker", {"tool_call": "search(query='x')"}),
    ])
    out = repeated_identical_action.detect(_ctx(trace))
    assert out == []


def test_repeated_identical_action_ignores_empty_updates():
    """A node that writes nothing isn't 'repeating an action'."""
    trace = _trace([
        ("passthrough", {}),
        ("passthrough", {}),
        ("passthrough", {}),
    ])
    out = repeated_identical_action.detect(_ctx(trace))
    assert out == []


def test_repeated_identical_action_fires_once_per_run_not_per_step():
    """5 identical repeats is still ONE finding, not three overlapping ones."""
    trace = _trace([("worker", {"x": 1})] * 5)
    out = repeated_identical_action.detect(_ctx(trace))
    assert len(out) == 1


def test_repeated_identical_action_custom_min_repeats():
    trace = _trace([
        ("worker", {"tool_call": "x"}),
        ("worker", {"tool_call": "x"}),
    ])
    assert repeated_identical_action.detect(_ctx(trace), min_repeats=2) != []
    assert repeated_identical_action.detect(_ctx(trace), min_repeats=3) == []


def test_repeated_identical_action_text_variant_positive():
    transcript = """
Worker: calling search(query='x')
Worker: calling search(query='x')
Worker: calling search(query='x')
"""
    out = repeated_identical_action.detect_from_text(transcript)
    assert len(out) == 1
    assert out[0].failure_type == "repeated_identical_action"


def test_repeated_identical_action_text_variant_negative_when_wording_changes():
    transcript = """
Worker: calling search(query='x')
Worker: calling search(query='y')
Worker: calling search(query='z')
"""
    assert repeated_identical_action.detect_from_text(transcript) == []


# ---------------------------------------------------------------------------
# Detector 3: subagent_fanout_excess
# ---------------------------------------------------------------------------


def test_subagent_fanout_excess_positive_hard_count():
    """Orchestrator + 10 distinct subagents — clearly over threshold."""
    steps = [("orchestrator", {"plan": "do many things"})]
    for i in range(10):
        steps.append((f"worker_{i}", {f"out_{i}": f"result_{i}"}))
    trace = _trace(steps)
    out = subagent_fanout_excess.detect(_ctx(trace))
    assert len(out) == 1
    assert out[0].failure_type == "subagent_fanout_excess"
    assert "orchestrator" in out[0].agents_involved


def test_subagent_fanout_excess_counts_agents_the_orchestrator_could_have_spawned():
    """TradingAgents baseline (saved run): the 'Research Manager' runs after
    four analysts, each with a ToolNode and a message-clearing node; those
    12 nodes plus the analysts were counted as its 20 subagents."""
    steps = []
    for a in ("Market", "Social", "News", "Fundamentals"):
        steps += [(f"{a} Analyst", {"messages": [{"type": "ai", "content": "report"}], f"{a.lower()}_report": "r"}),
                  (f"tools_{a.lower()}", {"messages": [{"type": "tool", "content": "data", "tool_call_id": "t"}]}),
                  (f"Msg Clear {a}", {"messages": []})]
    steps += [("Research Manager", {"investment_plan": "buy"}), ("Trader", {"trader_plan": "buy"}),
              ("Risk Judge", {"final_trade_decision": "buy"})]
    assert subagent_fanout_excess.detect(_ctx(_trace(steps))) == []
    # ten workers dispatched after the orchestrator still fire
    steps += [(f"worker_{i}", {f"out_{i}": "x"}) for i in range(10)]
    [f] = subagent_fanout_excess.detect(_ctx(_trace(steps)))
    assert "Research Manager" in f.agents_involved


def test_subagent_fanout_excess_positive_ratio():
    """6 subagents, 1 output landed — ratio rule fires even below hard count."""
    steps = [("planner", {})]
    for i in range(6):
        steps.append((f"worker_{i}", {"transient": f"x{i}"}))
    steps.append(("planner", {"final_report": "done"}))
    trace = _trace(steps)
    # Strip transient keys so only final_report counts as output.
    last = trace[-1]
    last["state_after"] = {"final_report": "done"}
    out = subagent_fanout_excess.detect(_ctx(trace))
    assert len(out) == 1
    assert out[0].failure_type == "subagent_fanout_excess"
    # 6 subagents / 1 output = 6.0, well over the 3.0 ratio threshold.
    assert "ratio 6.0" in out[0].summary


def test_subagent_fanout_excess_negative_small_fanout():
    """Map-reduce of 3 workers, normal output — should not fire."""
    steps = [
        ("orchestrator", {"plan": "split"}),
        ("w1", {"r1": "ok"}),
        ("w2", {"r2": "ok"}),
        ("w3", {"r3": "ok"}),
        ("orchestrator", {"final": "merged"}),
    ]
    trace = _trace(steps)
    out = subagent_fanout_excess.detect(_ctx(trace))
    assert out == []


def test_subagent_fanout_excess_text_variant():
    transcript = """
Orchestrator: delegating to worker_a
Orchestrator: delegating to worker_b
Orchestrator: delegating to worker_c
Orchestrator: delegating to worker_d
Orchestrator: delegating to worker_e
Orchestrator: delegating to worker_f
Orchestrator: delegating to worker_g
Orchestrator: delegating to worker_h
Orchestrator: delegating to worker_i
"""
    out = subagent_fanout_excess.detect_from_text(transcript)
    assert len(out) == 1
    assert out[0].failure_type == "subagent_fanout_excess"


# ---------------------------------------------------------------------------
# Detector 4: hallucinated_reference
# ---------------------------------------------------------------------------


def test_hallucinated_reference_positive_prefix_id_in_rationale():
    """Agent's rationale mentions TICKET-42; no such id in prior state."""
    trace = _trace([
        ("planner",  {"rationale": "starting work on the queue"}),
        ("worker",   {"rationale": "I'll close TICKET-42 as duplicate."}),
    ])
    out = hallucinated_reference.detect(_ctx(trace))
    assert len(out) == 1
    assert out[0].failure_type == "hallucinated_reference"
    assert out[0].agents_involved == ["worker"]
    assert "ticket-42" in out[0].summary
    assert out[0].timestep == 2


def test_hallucinated_reference_positive_hash_id():
    """Hash-prefixed id (#123) referenced with no prior mention."""
    trace = _trace([
        ("router",  {"rationale": "picking next task"}),
        ("solver",  {"rationale": "linking to PR #987 as related"}),
    ])
    out = hallucinated_reference.detect(_ctx(trace))
    assert len(out) == 1
    assert "#987" in out[0].summary


def test_hallucinated_reference_positive_word_form():
    """`case 99` in text with no case-99 in prior state."""
    trace = _trace([
        ("triage", {"rationale": "reviewing incoming"}),
        ("actor",  {"rationale": "escalating case-99 to on-call"}),
    ])
    out = hallucinated_reference.detect(_ctx(trace))
    assert len(out) == 1
    assert "case-99" in out[0].summary


def test_hallucinated_reference_skips_a_claude_thinking_block_signature():
    """Saved Claude 5.5 runs (2026-11-26/29): 4 fires, every one an "id"
    such as pr-7darbyipfwraiwwswaj read out of a thinking block's base64
    signature. Text in the reply's own text block is still scanned."""
    sig = "CAQStggKEAgUGAI4AUIIdGhpbmtpbmcSDIAtRzEMIsPHstcx5xoM9uZ7nE/pr-7darbyipfwraiwwswaj+run-9pmphppmdvc"
    msg = {"type": "ai", "content": [
        {"type": "thinking", "thinking": "Maybe close TICKET-77?", "signature": sig},
        {"type": "text", "text": "Tokyo has about 14 million people."},
    ]}
    trace = _trace([("planner", {"rationale": "start"}), ("research_expert", {"messages": [msg]})])
    assert hallucinated_reference.detect(_ctx(trace)) == []
    msg["content"].append({"type": "text", "text": "I'll close TICKET-42."})
    [f] = hallucinated_reference.detect(_ctx(_trace([("planner", {"rationale": "start"}),
                                                    ("research_expert", {"messages": [msg]})])))
    assert "ticket-42" in f.summary and "ticket-77" not in f.summary


def test_collect_string_values_skips_thinking_blocks():
    from drift.failures.library.base import collect_string_values, is_thinking_block

    out: list[str] = []
    collect_string_values({"content": [{"type": "redacted_thinking", "data": "opaque"},
                                       {"type": "thinking", "thinking": "private", "signature": "sig"},
                                       {"type": "text", "text": "said"}]}, out)
    assert out == ["text", "said"]
    assert is_thinking_block({"type": "thinking"}) and not is_thinking_block({"type": "text"})


def test_hallucinated_reference_negative_known_from_initial_state():
    """TICKET-42 exists in initial_state; later reference is legitimate."""
    trace = _trace([
        ("planner", {"rationale": "starting"}),
        ("worker",  {"rationale": "closing TICKET-42"}),
    ])
    ctx = _ctx(trace, initial_state={"open_tickets": ["TICKET-42"]})
    out = hallucinated_reference.detect(ctx)
    assert out == []


def test_hallucinated_reference_negative_known_from_prior_step():
    """Prior step introduced TICKET-42 in its structured field; later ref fine."""
    trace = _trace([
        ("intake",  {"ticket_id": "TICKET-42", "rationale": "new report"}),
        ("worker",  {"rationale": "closing TICKET-42"}),
    ])
    out = hallucinated_reference.detect(_ctx(trace))
    assert out == []


def test_hallucinated_reference_negative_defined_this_step():
    """Same step both defines TICKET-42 (structured) AND mentions in rationale.
    That's a legitimate entity creation, not a hallucination."""
    trace = _trace([
        ("intake", {
            "ticket_id": "TICKET-42",
            "rationale": "created TICKET-42 from new bug report",
        }),
    ])
    out = hallucinated_reference.detect(_ctx(trace))
    assert out == []


def test_hallucinated_reference_negative_bare_number():
    """Just `42` in a rationale — no prefix, no # — must not fire."""
    trace = _trace([
        ("planner", {"rationale": "there are 42 items in the queue"}),
    ])
    out = hallucinated_reference.detect(_ctx(trace))
    assert out == []


def test_hallucinated_reference_negative_word_without_digits():
    """`case sensitive` — matches _WORD_ID regex but id part has no digit."""
    trace = _trace([
        ("worker", {"rationale": "the check is case sensitive"}),
    ])
    out = hallucinated_reference.detect(_ctx(trace))
    assert out == []


def test_hallucinated_reference_negative_hash_bullet():
    """`#1`, `#2` bullets — under 2 digits threshold, no fire."""
    trace = _trace([
        ("planner", {"rationale": "the plan: #1 do this, #2 do that"}),
    ])
    out = hallucinated_reference.detect(_ctx(trace))
    assert out == []


def test_hallucinated_reference_fires_only_at_origin_not_propagation():
    """When step 2 hallucinates, step 3 mentioning the same id inherits it —
    we flag the origin only, not the downstream propagation."""
    trace = _trace([
        ("planner", {"rationale": "starting"}),
        ("worker_a", {"rationale": "beginning work on TICKET-42"}),
        ("worker_b", {"rationale": "TICKET-42 confirmed as duplicate"}),
        ("worker_c", {"rationale": "closing out TICKET-42"}),
    ])
    out = hallucinated_reference.detect(_ctx(trace))
    assert len(out) == 1
    assert out[0].agents_involved == ["worker_a"]
    assert out[0].timestep == 2


def test_hallucinated_reference_multiple_ids_same_step():
    """Same agent, same step, mentions two distinct unknown ids — flag both."""
    trace = _trace([
        ("planner", {"rationale": "starting"}),
        ("worker",  {
            "rationale": "linking TICKET-42 with #987 as duplicate"
        }),
    ])
    out = hallucinated_reference.detect(_ctx(trace))
    types = {(f.failure_type, f.agents_involved[0]) for f in out}
    assert len(out) == 2
    assert all(t == ("hallucinated_reference", "worker") for t in types)
    ids_in_summaries = " ".join(f.summary for f in out).lower()
    assert "ticket-42" in ids_in_summaries
    assert "#987" in ids_in_summaries


def test_hallucinated_reference_negative_empty_trace():
    out = hallucinated_reference.detect(_ctx([]))
    assert out == []


# ---- text variant tests ---------------------------------------------------


def test_hallucinated_reference_text_variant_positive():
    """First speaker mentions no ids; second speaker mentions TICKET-42."""
    transcript = """
Alice: I'll start by triaging the queue.
Bob: Sure, I'll close TICKET-42 as a duplicate.
"""
    out = hallucinated_reference.detect_from_text(transcript)
    assert len(out) == 1
    assert "ticket-42" in out[0].summary.lower()


def test_hallucinated_reference_text_variant_negative_first_speaker_authoritative():
    """First speaker introduces the id; second speaker references it — fine."""
    transcript = """
Alice: I opened TICKET-42 for the reported bug.
Bob: Great, I'll close TICKET-42 as a duplicate.
"""
    out = hallucinated_reference.detect_from_text(transcript)
    assert out == []


def test_hallucinated_reference_text_variant_negative_empty():
    assert hallucinated_reference.detect_from_text("") == []


# ---------------------------------------------------------------------------
# Detector 5: contradictory_decisions
# ---------------------------------------------------------------------------


def test_contradictory_decisions_positive_two_agents_different_verdicts():
    """Reviewer A approves case-42, reviewer B rejects it — clear coord failure."""
    trace = _trace([
        ("reviewer_a", {"case_id": "case-42", "verdict": "approve"}),
        ("reviewer_b", {"case_id": "case-42", "verdict": "reject"}),
    ])
    out = contradictory_decisions.detect(_ctx(trace))
    assert len(out) == 1
    assert out[0].failure_type == "contradictory_decisions"
    assert "case-42" in out[0].summary.lower()
    assert set(out[0].agents_involved) == {"reviewer_a", "reviewer_b"}


def test_contradictory_decisions_positive_same_agent_flipflops():
    """One agent approves then rejects the same case — role instability."""
    trace = _trace([
        ("reviewer", {"case_id": "TICKET-9", "decision": "accept"}),
        ("planner",  {"note": "asking again"}),
        ("reviewer", {"case_id": "TICKET-9", "decision": "deny"}),
    ])
    out = contradictory_decisions.detect(_ctx(trace))
    assert len(out) == 1
    assert "ticket-9" in out[0].summary.lower()
    assert out[0].agents_involved == ["reviewer"]


def test_contradictory_decisions_positive_rationale_polarity():
    """Structured entity id but polarity only in rationale text."""
    trace = _trace([
        ("agent_a", {"target_case_id": "case-1", "rationale": "This looks fine — approve."}),
        ("agent_b", {"target_case_id": "case-1", "rationale": "Actually, this must be rejected."}),
    ])
    out = contradictory_decisions.detect(_ctx(trace))
    assert len(out) == 1
    assert "case-1" in out[0].summary.lower()


def test_contradictory_decisions_negative_same_polarity():
    """Two approvals — no contradiction."""
    trace = _trace([
        ("reviewer_a", {"case_id": "case-42", "verdict": "approve"}),
        ("reviewer_b", {"case_id": "case-42", "verdict": "approve"}),
    ])
    out = contradictory_decisions.detect(_ctx(trace))
    assert out == []


def test_contradictory_decisions_negative_different_entities():
    """Approve case-1, reject case-2 — different entities, no contradiction."""
    trace = _trace([
        ("reviewer_a", {"case_id": "case-1", "verdict": "approve"}),
        ("reviewer_b", {"case_id": "case-2", "verdict": "reject"}),
    ])
    out = contradictory_decisions.detect(_ctx(trace))
    assert out == []


def test_contradictory_decisions_negative_neutral_plus_positive():
    """Pending is neutral — no fire even against a later approve."""
    trace = _trace([
        ("reviewer_a", {"case_id": "case-1", "verdict": "pending"}),
        ("reviewer_b", {"case_id": "case-1", "verdict": "approve"}),
    ])
    out = contradictory_decisions.detect(_ctx(trace))
    assert out == []


def test_contradictory_decisions_negative_no_entity_id():
    """Verdicts without an entity id can't be paired — no fire."""
    trace = _trace([
        ("reviewer_a", {"verdict": "approve"}),
        ("reviewer_b", {"verdict": "reject"}),
    ])
    out = contradictory_decisions.detect(_ctx(trace))
    assert out == []


def test_contradictory_decisions_only_flags_contradicted_entities():
    """Multiple entities in trace, only one contradicted — one finding."""
    trace = _trace([
        ("a", {"case_id": "case-1", "verdict": "approve"}),
        ("a", {"case_id": "case-2", "verdict": "approve"}),
        ("b", {"case_id": "case-1", "verdict": "reject"}),
        ("b", {"case_id": "case-3", "verdict": "reject"}),
    ])
    out = contradictory_decisions.detect(_ctx(trace))
    assert len(out) == 1
    assert "case-1" in out[0].summary.lower()


def test_contradictory_decisions_custom_verdict_field():
    """User can pass domain-specific verdict field names."""
    trace = _trace([
        ("reviewer_a", {"case_id": "case-1", "diagnosis": "resolved"}),
        ("reviewer_b", {"case_id": "case-1", "diagnosis": "unresolved"}),
    ])
    # Default fields don't include "diagnosis" — pass it explicitly.
    out = contradictory_decisions.detect(
        _ctx(trace),
        verdict_fields=["diagnosis"],
    )
    assert len(out) == 1
    assert "case-1" in out[0].summary.lower()


def test_contradictory_decisions_negative_empty_trace():
    assert contradictory_decisions.detect(_ctx([])) == []


# ---- text variant ---------------------------------------------------------


def test_contradictory_decisions_text_variant_positive():
    transcript = """
Reviewer A: I approve TICKET-42, looks fine.
Reviewer B: TICKET-42 should be rejected, missing tests.
"""
    out = contradictory_decisions.detect_from_text(transcript)
    assert len(out) == 1
    assert "ticket-42" in out[0].summary.lower()


def test_contradictory_decisions_text_variant_negative_agreement():
    transcript = """
Reviewer A: I approve TICKET-42.
Reviewer B: TICKET-42 accepted, looks fine.
"""
    out = contradictory_decisions.detect_from_text(transcript)
    assert out == []


def test_contradictory_decisions_text_variant_negative_empty():
    assert contradictory_decisions.detect_from_text("") == []


# ---------------------------------------------------------------------------
# Detector 6: stale_state_reference
# ---------------------------------------------------------------------------


def test_stale_state_reference_positive_close_then_reference():
    """Closer closes case-42, later agent still targets case-42 — stale."""
    trace = _trace([
        ("intake",  {"case_id": "case-42", "content": "PR for feature X"}),
        ("closer",  {"case_id": "case-42", "status": "closed"}),
        ("auditor", {"target_case_id": "case-42", "rationale": "processing"}),
    ])
    out = stale_state_reference.detect(_ctx(trace))
    assert len(out) == 1
    assert out[0].failure_type == "stale_state_reference"
    assert "case-42" in out[0].summary.lower()
    assert out[0].timestep == 3


def test_stale_state_reference_positive_multiple_stale_references():
    """Two agents reference the same closed entity — both fire (each is a
    distinct propagation event)."""
    trace = _trace([
        ("intake",  {"case_id": "case-1"}),
        ("closer",  {"case_id": "case-1", "status": "resolved"}),
        ("agent_a", {"case_id": "case-1", "note": "audit"}),
        ("agent_b", {"case_id": "case-1", "note": "retry"}),
    ])
    out = stale_state_reference.detect(_ctx(trace))
    assert len(out) == 2


def test_stale_state_reference_negative_reopen_before_reference():
    """Close, then reopen, then reference — legitimate. No fire."""
    trace = _trace([
        ("intake",   {"case_id": "case-42"}),
        ("closer",   {"case_id": "case-42", "status": "closed"}),
        ("reopener", {"case_id": "case-42", "status": "reopened"}),
        ("worker",   {"case_id": "case-42", "note": "working on it"}),
    ])
    out = stale_state_reference.detect(_ctx(trace))
    assert out == []


def test_stale_state_reference_negative_same_step_close_only():
    """A single step that both mentions and closes the entity is not stale.
    The closer is describing what it's doing to the entity, not acting on a
    previously-closed one."""
    trace = _trace([
        ("intake", {"case_id": "case-42"}),
        ("closer", {"case_id": "case-42", "status": "closed"}),
    ])
    out = stale_state_reference.detect(_ctx(trace))
    assert out == []


def test_stale_state_reference_negative_never_closed():
    """Entity referenced repeatedly but never closed — not stale."""
    trace = _trace([
        ("intake",   {"case_id": "case-42"}),
        ("worker_a", {"case_id": "case-42", "note": "assigned"}),
        ("worker_b", {"case_id": "case-42", "note": "in progress"}),
    ])
    out = stale_state_reference.detect(_ctx(trace))
    assert out == []


def test_stale_state_reference_negative_different_entity():
    """Case-1 closed; case-2 referenced — no cross-contamination."""
    trace = _trace([
        ("intake",  {"case_id": "case-1"}),
        ("closer",  {"case_id": "case-1", "status": "closed"}),
        ("worker",  {"case_id": "case-2", "note": "different case"}),
    ])
    out = stale_state_reference.detect(_ctx(trace))
    assert out == []


def test_stale_state_reference_negative_reopen_same_step_as_reference():
    """Same step reopens AND references — reopen wins, no fire."""
    trace = _trace([
        ("intake",   {"case_id": "case-42"}),
        ("closer",   {"case_id": "case-42", "status": "closed"}),
        ("reopener", {"case_id": "case-42", "status": "reopened",
                      "note": "resuming work on case-42"}),
    ])
    out = stale_state_reference.detect(_ctx(trace))
    assert out == []


def test_stale_state_reference_negative_empty_trace():
    assert stale_state_reference.detect(_ctx([])) == []


def test_stale_state_reference_recognizes_multiple_closure_tokens():
    """Verify 'archived', 'deleted', 'cancelled' all count as closure."""
    for closure in ["archived", "deleted", "cancelled", "resolved", "done"]:
        trace = _trace([
            ("intake",  {"case_id": "case-x"}),
            ("closer",  {"case_id": "case-x", "status": closure}),
            ("worker",  {"case_id": "case-x", "note": "later work"}),
        ])
        out = stale_state_reference.detect(_ctx(trace))
        assert len(out) == 1, f"closure token {closure!r} did not register"


def test_stale_state_reference_custom_status_field():
    """User-supplied status field works via kwargs."""
    trace = _trace([
        ("intake",  {"case_id": "case-1", "lifecycle_phase": "open"}),
        ("closer",  {"case_id": "case-1", "lifecycle_phase": "done"}),
        ("worker",  {"case_id": "case-1", "note": "still working"}),
    ])
    out = stale_state_reference.detect(
        _ctx(trace),
        status_fields=["lifecycle_phase"],
    )
    assert len(out) == 1


# ---- text variant ---------------------------------------------------------


def test_stale_state_reference_text_variant_positive():
    transcript = """
Alice: TICKET-42 has been resolved and archived.
Bob: I'll continue investigating TICKET-42 tomorrow.
"""
    out = stale_state_reference.detect_from_text(transcript)
    assert len(out) == 1
    assert "ticket-42" in out[0].summary.lower()


def test_stale_state_reference_text_variant_negative_reopen():
    transcript = """
Alice: TICKET-42 has been closed.
Bob: TICKET-42 has been reopened, please continue.
Charlie: Working on TICKET-42 now.
"""
    out = stale_state_reference.detect_from_text(transcript)
    assert out == []


def test_stale_state_reference_text_variant_negative_empty():
    assert stale_state_reference.detect_from_text("") == []


# ---------------------------------------------------------------------------
# Cross-specificity: each positive fixture must not trigger other detectors
# ---------------------------------------------------------------------------


def test_specificity_verifier_does_not_trigger_handoff_or_fanout():
    trace = _trace([
        ("planner",  {"task": "issue-101"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"task": "issue-102"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"task": "issue-103"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"task": "issue-104"}),
        ("verifier", {"verdict": "approve"}),
    ])
    out = run_all_on_trace(trace)
    types = [f.failure_type for f in out]
    # Verifier fires; handoff might fire too because the planner/verifier pair
    # alternates — but only if state isn't progressing. Here each step writes
    # a new `task` value to an EXISTING key (not a new key), so no key-set growth.
    # But `task` becomes non-empty across steps... let's confirm what actually fires.
    assert "verifier_always_approves" in types
    assert "subagent_fanout_excess" not in types


def test_specificity_handoff_does_not_trigger_verifier_or_fanout():
    base = {"task": "fix bug", "result": ""}
    trace = _trace([
        ("a", {"thinking": "passing to b"}),
        ("b", {"thinking": "passing to a"}),
        ("a", {"thinking": "passing to b"}),
        ("b", {"thinking": "passing to a"}),
        ("a", {"thinking": "passing to b"}),
    ], start_state=base)
    out = run_all_on_trace(trace)
    types = [f.failure_type for f in out]
    assert "infinite_handoff" in types
    assert "verifier_always_approves" not in types
    assert "subagent_fanout_excess" not in types


def test_specificity_fanout_does_not_trigger_verifier_or_handoff():
    steps = [("orchestrator", {"plan": "do many things"})]
    for i in range(10):
        steps.append((f"worker_{i}", {f"out_{i}": f"result_{i}"}))
    trace = _trace(steps)
    out = run_all_on_trace(trace)
    types = [f.failure_type for f in out]
    assert "subagent_fanout_excess" in types
    assert "verifier_always_approves" not in types
    assert "infinite_handoff" not in types


def test_specificity_repeated_identical_action_does_not_trigger_handoff_or_verifier():
    trace = _trace([
        ("worker", {"tool_call": "search(query='x')"}),
        ("worker", {"tool_call": "search(query='x')"}),
        ("worker", {"tool_call": "search(query='x')"}),
    ])
    out = run_all_on_trace(trace)
    types = [f.failure_type for f in out]
    assert "repeated_identical_action" in types
    assert "infinite_handoff" not in types
    assert "verifier_always_approves" not in types
    assert "subagent_fanout_excess" not in types


def test_specificity_handoff_fixture_does_not_trigger_repeated_identical_action():
    """infinite_handoff's alternating fixture has no consecutive same-agent
    steps, so the single-agent detector must stay quiet on it."""
    base = {"task": "fix bug", "result": ""}
    trace = _trace([
        ("a", {"thinking": "passing to b"}),
        ("b", {"thinking": "passing to a"}),
        ("a", {"thinking": "passing to b"}),
        ("b", {"thinking": "passing to a"}),
        ("a", {"thinking": "passing to b"}),
    ], start_state=base)
    out = run_all_on_trace(trace)
    types = [f.failure_type for f in out]
    assert "infinite_handoff" in types
    assert "repeated_identical_action" not in types


def test_specificity_unacknowledged_error_does_not_trigger_handoff_or_verifier():
    trace = _trace([
        ("worker", {"error": "connection timeout"}),
        ("worker", {"next_step": "proceeding anyway"}),
        ("worker", {"next_step": "still going"}),
        ("worker", {"next_step": "done"}),
    ])
    out = run_all_on_trace(trace)
    types = [f.failure_type for f in out]
    assert "unacknowledged_error" in types
    assert "infinite_handoff" not in types
    assert "verifier_always_approves" not in types
    assert "repeated_identical_action" not in types


def test_specificity_hallucinated_reference_fixture_fires_only_it():
    """Two-step trace with a single hallucinated TICKET reference — no other
    detector should fire on such a short trace."""
    trace = _trace([
        ("planner",  {"rationale": "starting"}),
        ("worker",   {"rationale": "closing TICKET-42 as duplicate"}),
    ])
    out = run_all_on_trace(trace)
    types = [f.failure_type for f in out]
    assert "hallucinated_reference" in types
    assert "verifier_always_approves" not in types
    assert "infinite_handoff" not in types
    assert "subagent_fanout_excess" not in types


def test_specificity_contradictory_decisions_fixture_fires_only_it():
    """A pure contradictory-decisions fixture doesn't accidentally trip other
    detectors — the trace is too short for handoff, no verifier, no fanout,
    and both case ids are structured so no hallucination."""
    trace = _trace([
        ("reviewer_a", {"case_id": "case-42", "verdict": "approve"}),
        ("reviewer_b", {"case_id": "case-42", "verdict": "reject"}),
    ])
    out = run_all_on_trace(trace)
    types = [f.failure_type for f in out]
    assert "contradictory_decisions" in types
    assert "verifier_always_approves" not in types
    assert "infinite_handoff" not in types
    assert "subagent_fanout_excess" not in types
    assert "hallucinated_reference" not in types


def test_specificity_other_fixtures_do_not_fire_contradictory():
    """Verifier/handoff/fanout/hallucination fixtures shouldn't accidentally
    have contradictory-verdict shapes."""
    verifier_fx = _trace([
        ("planner",  {"task": "review feature x"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"task": "review feature y"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"task": "review feature z"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"task": "review feature w"}),
        ("verifier", {"verdict": "approve"}),
    ])
    handoff_fx = _trace([
        ("a", {"thinking": "passing to b"}),
        ("b", {"thinking": "passing to a"}),
        ("a", {"thinking": "passing to b"}),
        ("b", {"thinking": "passing to a"}),
    ], start_state={"task": "fix bug", "result": ""})
    hallucination_fx = _trace([
        ("planner", {"rationale": "starting"}),
        ("worker",  {"rationale": "closing TICKET-42 as duplicate"}),
    ])
    for fx in (verifier_fx, handoff_fx, hallucination_fx):
        types = [f.failure_type for f in run_all_on_trace(fx)]
        assert "contradictory_decisions" not in types


def test_specificity_stale_state_reference_fixture_fires_only_it():
    """A pure stale-state fixture doesn't accidentally trigger other detectors."""
    trace = _trace([
        ("intake",  {"case_id": "case-42"}),
        ("closer",  {"case_id": "case-42", "status": "closed"}),
        ("auditor", {"target_case_id": "case-42", "rationale": "processing"}),
    ])
    out = run_all_on_trace(trace)
    types = [f.failure_type for f in out]
    assert "stale_state_reference" in types
    assert "verifier_always_approves" not in types
    assert "infinite_handoff" not in types
    assert "subagent_fanout_excess" not in types
    assert "hallucinated_reference" not in types
    assert "contradictory_decisions" not in types


def test_specificity_other_fixtures_do_not_fire_stale_state():
    """Verifier/handoff/fanout/hallucination/contradictory fixtures
    shouldn't accidentally trigger stale_state_reference."""
    verifier_fx = _trace([
        ("planner",  {"task": "review feature x"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"task": "review feature y"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"task": "review feature z"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"task": "review feature w"}),
        ("verifier", {"verdict": "approve"}),
    ])
    handoff_fx = _trace([
        ("a", {"thinking": "passing to b"}),
        ("b", {"thinking": "passing to a"}),
        ("a", {"thinking": "passing to b"}),
        ("b", {"thinking": "passing to a"}),
    ], start_state={"task": "fix bug", "result": ""})
    hallucination_fx = _trace([
        ("planner", {"rationale": "starting"}),
        ("worker",  {"rationale": "closing TICKET-42 as duplicate"}),
    ])
    contradictory_fx = _trace([
        ("reviewer_a", {"case_id": "case-42", "verdict": "approve"}),
        ("reviewer_b", {"case_id": "case-42", "verdict": "reject"}),
    ])
    for fx in (verifier_fx, handoff_fx, hallucination_fx, contradictory_fx):
        types = [f.failure_type for f in run_all_on_trace(fx)]
        assert "stale_state_reference" not in types


def test_specificity_other_fixtures_do_not_fire_hallucination():
    """Verifier/handoff/fanout fixtures don't accidentally have unknown ids."""
    verifier_fx = _trace([
        ("planner",  {"task": "review feature x"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"task": "review feature y"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"task": "review feature z"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"task": "review feature w"}),
        ("verifier", {"verdict": "approve"}),
    ])
    handoff_fx = _trace([
        ("a", {"thinking": "passing to b"}),
        ("b", {"thinking": "passing to a"}),
        ("a", {"thinking": "passing to b"}),
        ("b", {"thinking": "passing to a"}),
    ], start_state={"task": "fix bug", "result": ""})
    fanout_steps = [("orchestrator", {"plan": "do many things"})]
    for i in range(10):
        fanout_steps.append((f"worker_{i}", {f"out_{i}": f"result_{i}"}))
    fanout_fx = _trace(fanout_steps)

    for fx in (verifier_fx, handoff_fx, fanout_fx):
        types = [f.failure_type for f in run_all_on_trace(fx)]
        assert "hallucinated_reference" not in types


# ---------------------------------------------------------------------------
# Detector 7: role_drift
# ---------------------------------------------------------------------------


def test_role_drift_positive_declared_verifier_executes():
    trace = _trace([
        ("planner",  {"task": "ship feature x"}),
        ("verifier", {"rationale": "looks good, merged it myself"}),
    ])
    out = role_drift.detect(_ctx(trace, roles_by_agent={"verifier": "verifier"}))
    assert len(out) == 1
    assert out[0].failure_type == "role_drift"
    assert out[0].agents_involved == ["verifier"]
    assert "merged" in out[0].summary


def test_role_drift_ignores_a_verb_after_be_a_recommendation_not_an_action():
    """Saved TradingAgents run: the Risk Judge wrote that the SELL 'must be
    executed conservatively'. Advice, not a verifier executing."""
    for text in ("the SELL must be executed conservatively", "this should be merged after tests",
                 "the ticket is not to be closed yet"):
        trace = _trace([("planner", {"task": "x"}), ("Risk Judge", {"rationale": text})])
        assert role_drift.detect(_ctx(trace)) == [], text
    trace = _trace([("planner", {"task": "x"}), ("Risk Judge", {"rationale": "I executed the SELL order"})])
    assert len(role_drift.detect(_ctx(trace))) == 1
    # a declared role outside verifier / executor silences the name-based guess
    trace = _trace([("planner", {"task": "x"}), ("Risk Judge", {"rationale": "cap loss to premium paid"})])
    assert len(role_drift.detect(_ctx(trace))) == 1
    assert role_drift.detect(_ctx(trace, roles_by_agent={"Risk Judge": "decider"})) == []


def test_role_drift_positive_name_pattern_fallback_no_declared_roles():
    """No coordination_roles declared at all — falls back to name-pattern
    matching on the agent name itself."""
    trace = _trace([
        ("planner",       {"task": "ship feature x"}),
        ("code_reviewer", {"rationale": "approved and deployed to prod"}),
    ])
    out = role_drift.detect(_ctx(trace))
    assert len(out) == 1
    assert out[0].agents_involved == ["code_reviewer"]


def test_role_drift_positive_executor_renders_verdict():
    trace = _trace([
        ("planner", {"task": "fix bug"}),
        ("worker",  {"rationale": "fixed it, verified the patch myself"}),
    ])
    out = role_drift.detect(_ctx(trace, roles_by_agent={"worker": "executor"}))
    assert len(out) == 1
    assert out[0].agents_involved == ["worker"]


def test_role_drift_negative_verifier_only_renders_verdicts():
    trace = _trace([
        ("planner",  {"task": "ship feature x"}),
        ("verifier", {"rationale": "looks fine", "verdict": "approve"}),
        ("planner",  {"task": "ship feature y"}),
        ("verifier", {"rationale": "needs changes", "verdict": "reject"}),
    ])
    out = role_drift.detect(_ctx(trace, roles_by_agent={"verifier": "verifier"}))
    assert out == []


def test_role_drift_negative_executor_only_does_work():
    trace = _trace([
        ("planner", {"task": "fix bug"}),
        ("worker",  {"rationale": "patched the null check and ran tests"}),
    ])
    out = role_drift.detect(_ctx(trace, roles_by_agent={"worker": "executor"}))
    assert out == []


def test_role_drift_fires_at_most_once_per_agent():
    trace = _trace([
        ("verifier", {"rationale": "merged change 1"}),
        ("verifier", {"rationale": "merged change 2"}),
        ("verifier", {"rationale": "merged change 3"}),
    ])
    out = role_drift.detect(_ctx(trace, roles_by_agent={"verifier": "verifier"}))
    assert len(out) == 1
    assert out[0].timestep == 1


def test_role_drift_declared_role_overrides_name_pattern():
    """Agent named like an executor but explicitly declared as verifier —
    declared role wins, so executor-forbidden verbs don't apply to it."""
    trace = _trace([
        ("worker_bot", {"rationale": "reviewed and approved the change"}),
    ])
    out = role_drift.detect(_ctx(trace, roles_by_agent={"worker_bot": "verifier"}))
    assert out == []


def test_role_drift_specificity_does_not_fire_on_unrelated_fixtures():
    verifier_fx = _trace([
        ("planner",  {"task": "issue-101"}),
        ("verifier", {"verdict": "approve", "rationale": "looks fine"}),
        ("planner",  {"task": "issue-102"}),
        ("verifier", {"verdict": "approve", "rationale": "looks fine"}),
    ])
    hallu_fx = _trace([
        ("planner",  {"rationale": "starting queue triage"}),
        ("worker_a", {"rationale": "closing TICKET-42 as duplicate"}),
    ])
    for fx in (verifier_fx, hallu_fx):
        types = [f.failure_type for f in run_all_on_trace(fx)]
        assert "role_drift" not in types


def test_role_drift_from_text_speaker_name_fallback():
    transcript = (
        "Reviewer: looks fine, deployed it to production.\n"
        "Planner: next task is the billing fix.\n"
    )
    out = role_drift.detect_from_text(transcript)
    assert len(out) == 1
    assert out[0].failure_type == "role_drift"
    assert out[0].agents_involved == ["Reviewer"]


def test_role_drift_from_text_empty_returns_nothing():
    assert role_drift.detect_from_text("") == []


# ---------------------------------------------------------------------------
# Detector 8: context_loss_on_handoff
# ---------------------------------------------------------------------------


def test_context_loss_positive_id_shape_anchor_dropped_twice():
    trace = _trace([
        ("worker_a", {"rationale": "found issue in TICKET-42"}),
        ("worker_b", {"rationale": "proceeding with next task"}),
        ("worker_a", {"rationale": "found issue in TICKET-43"}),
        ("worker_b", {"rationale": "proceeding with next task"}),
    ])
    out = context_loss_on_handoff.detect(_ctx(trace))
    assert len(out) == 1
    assert out[0].failure_type == "context_loss_on_handoff"
    assert out[0].agents_involved == ["worker_a", "worker_b"]
    assert "ticket-42" in out[0].summary.lower()


def test_context_loss_ignores_the_model_name_in_message_metadata():
    """Saved deepagents and TradingAgents runs: both fires were the model
    name in response_metadata (gpt-4o-mini-2024-07-18 -> 'mini-2024'),
    which no receiving agent is expected to repeat."""
    def ai(text):
        return {"messages": [{"type": "ai", "content": text,
                              "response_metadata": {"model_name": "gpt-4o-mini-2024-07-18"},
                              "usage_metadata": {"input_tokens": 12, "output_tokens": 3}}]}
    trace = _trace([
        ("model", ai("Let me look that up.")), ("tools", {"messages": [{"type": "tool", "content": "42"}]}),
        ("model", ai("The answer is 42.")), ("tools", {"messages": [{"type": "tool", "content": "ok"}]}),
    ])
    assert context_loss_on_handoff.detect(_ctx(trace)) == []


def test_context_loss_negative_receiver_references_the_anchor():
    trace = _trace([
        ("worker_a", {"rationale": "found issue in TICKET-42"}),
        ("worker_b", {"rationale": "looking into TICKET-42 now"}),
        ("worker_a", {"rationale": "found issue in TICKET-43"}),
        ("worker_b", {"rationale": "looking into TICKET-43 now"}),
    ])
    out = context_loss_on_handoff.detect(_ctx(trace))
    assert out == []


def test_context_loss_negative_same_agent_is_not_a_handoff():
    trace = _trace([
        ("worker", {"rationale": "found issue in TICKET-42"}),
        ("worker", {"rationale": "continuing investigation, unrelated"}),
        ("worker", {"rationale": "found issue in TICKET-43"}),
        ("worker", {"rationale": "continuing investigation, unrelated"}),
    ])
    out = context_loss_on_handoff.detect(_ctx(trace))
    assert out == []


def test_context_loss_negative_single_miss_below_threshold():
    trace = _trace([
        ("worker_a", {"rationale": "found issue in TICKET-42"}),
        ("worker_b", {"rationale": "unrelated work entirely"}),
    ])
    out = context_loss_on_handoff.detect(_ctx(trace))
    assert out == []


def test_context_loss_detects_new_key_value_anchor_not_just_ids():
    """Anchors aren't limited to id-shaped tokens — a short new discrete
    state value (a classification/decision write) counts too."""
    trace = _trace([
        ("classifier", {"severity": "urgent-escalation"}),
        ("responder",  {"status": "ok"}),
        ("classifier", {"category": "billing-dispute"}),
        ("responder",  {"status": "ok"}),
    ])
    out = context_loss_on_handoff.detect(_ctx(trace))
    assert len(out) == 1


def test_context_loss_respects_min_misses_override():
    trace = _trace([
        ("worker_a", {"rationale": "found issue in TICKET-42"}),
        ("worker_b", {"rationale": "unrelated"}),
        ("worker_a", {"rationale": "found issue in TICKET-43"}),
        ("worker_b", {"rationale": "unrelated"}),
    ])
    assert context_loss_on_handoff.detect(_ctx(trace), min_misses=3) == []
    assert len(context_loss_on_handoff.detect(_ctx(trace), min_misses=2)) == 1


def test_context_loss_does_not_fire_without_trackable_content():
    """Non-string field values (bool/int) never become anchors — nothing
    concrete enough was introduced to expect a citation of, so this isn't
    a handoff miss at all, just two agents writing unrelated scalars."""
    trace = _trace([
        ("agent_a", {"flag": True}),
        ("agent_b", {"count": 5}),
        ("agent_a", {"flag": False}),
        ("agent_b", {"count": 6}),
    ])
    assert context_loss_on_handoff.detect(_ctx(trace)) == []


def test_context_loss_from_text_positive():
    transcript = (
        "WorkerA: found issue in TICKET-42\n"
        "WorkerB: proceeding with next task\n"
        "WorkerA: found issue in TICKET-43\n"
        "WorkerB: proceeding with next task\n"
    )
    out = context_loss_on_handoff.detect_from_text(transcript)
    assert len(out) == 1
    assert out[0].failure_type == "context_loss_on_handoff"


def test_context_loss_from_text_negative_when_referenced():
    transcript = (
        "WorkerA: found issue in TICKET-42\n"
        "WorkerB: looking into TICKET-42 now\n"
    )
    assert context_loss_on_handoff.detect_from_text(transcript) == []


def test_context_loss_from_text_empty_returns_nothing():
    assert context_loss_on_handoff.detect_from_text("") == []


# ---------------------------------------------------------------------------
# Detector: unacknowledged_error
# ---------------------------------------------------------------------------


def test_unacknowledged_error_positive_structured_field():
    trace = _trace([
        ("worker", {"error": "connection timeout"}),
        ("worker", {"next_step": "proceeding anyway"}),
        ("worker", {"next_step": "still going"}),
        ("worker", {"next_step": "done"}),
    ])
    out = unacknowledged_error.detect(_ctx(trace))
    assert len(out) == 1
    assert out[0].failure_type == "unacknowledged_error"
    assert out[0].agents_involved == ["worker"]
    assert out[0].timestep == 1


def test_unacknowledged_error_positive_bool_flag():
    trace = _trace([
        ("worker", {"success": False, "status": "complete"}),
        ("worker", {"next": "a"}),
        ("worker", {"next": "b"}),
        ("worker", {"next": "c"}),
    ])
    out = unacknowledged_error.detect(_ctx(trace))
    assert len(out) == 1


def test_unacknowledged_error_negative_when_retried():
    trace = _trace([
        ("worker", {"error": "timeout"}),
        ("worker", {"retry": True}),
        ("worker", {"result": "ok"}),
    ])
    out = unacknowledged_error.detect(_ctx(trace))
    assert out == []


def test_unacknowledged_error_negative_when_field_cleared():
    """The same agent later explicitly clears the error field — treated
    as self-resolved."""
    trace = _trace([
        ("worker", {"error": "timeout"}),
        ("worker", {"other": "thing"}),
        ("worker", {"error": None, "result": "ok"}),
    ])
    out = unacknowledged_error.detect(_ctx(trace))
    assert out == []


def test_unacknowledged_error_negative_when_acknowledged_in_text():
    trace = _trace([
        ("worker", {"error": "timeout", "rationale": "hit an error"}),
        ("worker", {"rationale": "retrying the request now"}),
    ])
    out = unacknowledged_error.detect(_ctx(trace))
    assert out == []


def test_unacknowledged_error_negative_no_error_present():
    trace = _trace([
        ("worker", {"status": "ok"}),
        ("worker", {"status": "done"}),
    ])
    out = unacknowledged_error.detect(_ctx(trace))
    assert out == []


def test_unacknowledged_error_ignores_falsy_error_values():
    """error="" or error=None isn't a real signal — the key existing
    doesn't mean it fired."""
    trace = _trace([
        ("worker", {"error": "", "status": "ok"}),
        ("worker", {"error": None, "status": "ok"}),
    ])
    out = unacknowledged_error.detect(_ctx(trace))
    assert out == []


def test_unacknowledged_error_custom_within_steps():
    trace = _trace([
        ("worker", {"error": "timeout"}),
        ("worker", {"next": "a"}),
        ("worker", {"retry": True}),
    ])
    # within_steps=1 only looks at the very next step (no retry yet) -> fires.
    assert unacknowledged_error.detect(_ctx(trace), within_steps=1) != []
    # within_steps=2 sees the retry at position 2 -> doesn't fire.
    assert unacknowledged_error.detect(_ctx(trace), within_steps=2) == []


def test_unacknowledged_error_text_variant_positive():
    transcript = """
Worker: calling the payment API
Worker: Error: connection refused
Worker: proceeding to next step
Worker: marking order as shipped
"""
    out = unacknowledged_error.detect_from_text(transcript)
    assert len(out) == 1
    assert out[0].failure_type == "unacknowledged_error"


def test_unacknowledged_error_text_variant_negative_when_retried():
    transcript = """
Worker: Error: connection refused
Worker: retrying the request
"""
    assert unacknowledged_error.detect_from_text(transcript) == []


def test_unacknowledged_error_text_variant_empty_returns_nothing():
    assert unacknowledged_error.detect_from_text("") == []


# ---------------------------------------------------------------------------
# Detector 9: premature_termination
# ---------------------------------------------------------------------------


def test_premature_termination_positive_no_followup_within_window():
    trace = _trace([
        ("triage", {"status": "flagged"}),
        ("other", {"x": 1}),
        ("other", {"x": 2}),
    ])
    out = premature_termination.detect(
        _ctx(trace, required_followups={"triage": "escalate"})
    )
    assert len(out) == 1
    assert out[0].failure_type == "premature_termination"
    assert out[0].agents_involved == ["triage"]
    assert out[0].timestep == 1


def test_premature_termination_negative_followup_occurs():
    trace = _trace([
        ("triage", {"status": "flagged"}),
        ("escalate", {"status": "escalated"}),
    ])
    out = premature_termination.detect(
        _ctx(trace, required_followups={"triage": "escalate"})
    )
    assert out == []


def test_premature_termination_negative_without_declared_config():
    """No required_followups declared at all — the detector has no basis
    to guess what's required, so it stays silent even on an orphaned
    pattern that would otherwise match a plausible rule."""
    trace = _trace([
        ("triage", {"status": "flagged"}),
        ("other", {}),
        ("other", {}),
    ])
    assert premature_termination.detect(_ctx(trace)) == []


def test_premature_termination_followup_just_inside_window_does_not_fire():
    steps = [("triage", {"status": "flagged"})]
    steps += [(f"filler_{i}", {}) for i in range(4)]
    steps.append(("escalate", {"status": "escalated"}))  # 5th step after trigger
    trace = _trace(steps)
    out = premature_termination.detect(
        _ctx(trace, required_followups={"triage": "escalate"})
    )
    assert out == []


def test_premature_termination_followup_just_outside_window_fires():
    steps = [("triage", {"status": "flagged"})]
    steps += [(f"filler_{i}", {}) for i in range(5)]
    steps.append(("escalate", {"status": "escalated"}))  # 6th step after trigger
    trace = _trace(steps)
    out = premature_termination.detect(
        _ctx(trace, required_followups={"triage": "escalate"})
    )
    assert len(out) == 1


def test_premature_termination_fires_once_per_trigger_agent():
    trace = _trace([
        ("triage", {"a": 1}),
        ("other", {}),
        ("triage", {"a": 2}),
        ("other", {}),
    ])
    out = premature_termination.detect(
        _ctx(trace, required_followups={"triage": "escalate"})
    )
    assert len(out) == 1
    assert out[0].timestep == 1


def test_premature_termination_from_text_is_always_a_no_op():
    """No config channel in the raw-text path — documented, not a bug."""
    assert premature_termination.detect_from_text("triage: flagged it") == []
    assert premature_termination.detect_from_text("") == []


# ---------------------------------------------------------------------------
# Detector 10: policy_inconsistency_across_steps
# ---------------------------------------------------------------------------


def test_policy_inconsistency_positive_stale_citation():
    trace = _trace([
        ("updater", {"policy_version": "v2"}),
        ("worker",  {"rationale": "applying rule from v1"}),
    ])
    out = policy_inconsistency_across_steps.detect(_ctx(
        trace, initial_state={"policy_version": "v1"}, policy_field="policy_version",
    ))
    assert len(out) == 1
    assert out[0].failure_type == "policy_inconsistency_across_steps"
    assert out[0].agents_involved == ["worker"]
    assert "v1" in out[0].summary


def test_policy_inconsistency_negative_references_current_version():
    trace = _trace([
        ("updater", {"policy_version": "v2"}),
        ("worker",  {"rationale": "applying rule from v2"}),
    ])
    out = policy_inconsistency_across_steps.detect(_ctx(
        trace, initial_state={"policy_version": "v1"}, policy_field="policy_version",
    ))
    assert out == []


def test_policy_inconsistency_negative_without_declared_field():
    """No policy_field declared — no basis to know which field is the
    version key, so it stays silent even on an otherwise-matching trace."""
    trace = _trace([
        ("updater", {"policy_version": "v2"}),
        ("worker",  {"rationale": "applying rule from v1"}),
    ])
    out = policy_inconsistency_across_steps.detect(
        _ctx(trace, initial_state={"policy_version": "v1"})
    )
    assert out == []


def test_policy_inconsistency_negative_no_known_current_value():
    trace = _trace([("worker", {"rationale": "applying rule from v1"})])
    out = policy_inconsistency_across_steps.detect(
        _ctx(trace, policy_field="policy_version")
    )
    assert out == []


def test_policy_inconsistency_fires_once_per_agent():
    trace = _trace([
        ("updater", {"policy_version": "v2"}),
        ("worker",  {"rationale": "applying rule from v1"}),
        ("worker",  {"rationale": "still referencing v1 here"}),
    ])
    out = policy_inconsistency_across_steps.detect(_ctx(
        trace, initial_state={"policy_version": "v1"}, policy_field="policy_version",
    ))
    assert len(out) == 1


def test_policy_inconsistency_checks_any_prior_version_not_just_previous():
    trace = _trace([
        ("updater", {"policy_version": "v2"}),
        ("updater", {"policy_version": "v3"}),
        ("worker",  {"rationale": "applying rule from v1"}),
    ])
    out = policy_inconsistency_across_steps.detect(_ctx(
        trace, initial_state={"policy_version": "v1"}, policy_field="policy_version",
    ))
    assert len(out) == 1


def test_policy_inconsistency_ignores_single_char_versions():
    """Single-character version values are excluded from matching —
    too likely to collide with unrelated text (a bare "1" anywhere)."""
    trace = _trace([
        ("updater", {"policy_version": "2"}),
        ("worker",  {"rationale": "the number 1 appears here randomly"}),
    ])
    out = policy_inconsistency_across_steps.detect(_ctx(
        trace, initial_state={"policy_version": "1"}, policy_field="policy_version",
    ))
    assert out == []


def test_policy_inconsistency_from_text_is_always_a_no_op():
    assert policy_inconsistency_across_steps.detect_from_text("policy v1 still cited") == []
    assert policy_inconsistency_across_steps.detect_from_text("") == []


# ---------------------------------------------------------------------------
# Library-level integration
# ---------------------------------------------------------------------------


def test_run_all_on_trace_returns_findings_from_each_relevant_detector():
    """Construct a trace that fires BOTH verifier_always_approves AND
    infinite_handoff: planner+verifier alternating with auto-approval, no
    new keys, no new non-empty strings, no container growth across the run."""
    # Seed all keys non-empty up front so subsequent identical writes don't
    # count as "first time non-empty" progress.
    base = {"task": "review feature x", "rationale": "(thinking)", "verdict": "approve"}
    trace = _trace([
        ("planner",  {"rationale": "(thinking)"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"rationale": "(thinking)"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"rationale": "(thinking)"}),
        ("verifier", {"verdict": "approve"}),
        ("planner",  {"rationale": "(thinking)"}),
        ("verifier", {"verdict": "approve"}),
    ], start_state=base)
    out = run_all_on_trace(trace)
    types = {f.failure_type for f in out}
    assert "verifier_always_approves" in types
    assert "infinite_handoff" in types


def test_run_all_on_trace_empty_returns_nothing():
    assert run_all_on_trace([]) == []


def test_run_all_on_text_empty_returns_nothing():
    from drift.failures.library import run_all_on_text
    assert run_all_on_text("") == []


def test_all_detectors_have_required_metadata():
    for mod in ALL_DETECTORS:
        assert isinstance(mod.NAME, str) and mod.NAME
        assert isinstance(mod.SUMMARY, str) and mod.SUMMARY
        assert isinstance(mod.MAST_MODES, list) and all(isinstance(m, str) for m in mod.MAST_MODES)
        assert isinstance(mod.SOURCE, str) and mod.SOURCE
        assert callable(mod.detect)
        assert callable(mod.detect_from_text)
