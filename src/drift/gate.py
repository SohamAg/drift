"""Pass/fail gate over a shaped drift result — the CI half of drift.

`drift run` produces the shaped result dict (see drift.adapters.serialize);
this module decides whether it passes. The same rules run inside
`drift run --fail-on ...` and over a saved JSON with `drift gate`, so a
pipeline can split "run on the expensive box" from "decide in CI".

Rules are deliberately few and literal. A gate that needs a DSL to
express is a gate nobody will trust at 2am:

    crash                 any perturbation crashed (recursion-limit loops count)
    recursion_limit       any perturbation looped to LangGraph's recursion limit
    diverge               any perturbation diverged (after the noise cascade)
    intermittent          any perturbation's rollouts disagreed (needs rollouts > 1)
    finding               any coordination-detector finding, baseline or perturbed
    finding:<type>        a specific detector fired, e.g. finding:injected_instruction_followed
    baseline_finding      a detector fired on the UNPERTURBED run (a bug without chaos)
    guideline             any user guideline rule (drift.yml `rules:`) was violated
    judge                 any LLM-judge finding
    max_crash_rate=<0..1> crashed / perturbations above this fraction
    max_diverge_rate=<0..1>
    max_cost=<USD>        the run cost more than USD; needs `drift run --price-table`.
                          Skipped with a note when the result has no cost; a
                          model the table did not price is noted, its cost left out
    max_tokens=<N>        the run's model calls used more than N tokens in total
                          (baseline + every perturbation rollout). Needs a graph
                          whose model messages carry usage; with none recorded
                          the rule is skipped with a note, never passed silently

Against a previous result (`--against previous.json`, e.g. main's last run):

    new_finding           a coordination-finding type fires now that did not before
    new_crash             a perturbation crashes now that ran clean before (matched
                          by event name, so keep --seed fixed), or the baseline
                          newly crashes
    new_event_crash       a perturbation that did not exist in the previous result
                          crashes (a new fault layer, a new tool, a schema change);
                          new_crash cannot see these because it has nothing to
                          match them against
    regression            anything drift.regression.compare flags as a regression:
                          new finding types, crash rate up >5pp, divergence rate up
                          >10pp, mean runtime up >50%, more intermittent outcomes,
                          baseline tokens up >50% and at least 500

With no previous result those three are skipped with a note, not failed:
the first run on a branch has nothing to regress against.

Thresholds are fractions of the perturbations that ran, not of the schema's
pattern count, so a run with `max_perturbations=4` is judged on those 4. A
fault reported "not applied" (fault_fired False) never ran and is excluded.

A perturbation lost to the model provider (crash_class "provider_error":
a rate limit, timeout, 5xx, rejected key) is excluded the same way, but
never passed silently: with any rule given, the report carries a
`provider_error` violation saying the run must be repeated (ADR-0016).

A gate never passes vacuously: when rules are given and the run scheduled
ZERO perturbations (a light intensity on a one-field schema can do that),
the report carries a `no_perturbations` violation. Nothing was tested, so
nothing passed. Seen live: `drift run --target supervisor_basic --preset
quick` on a messages-only state → 0 perturbations → it would have said
PASS.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: Presets mirror src/drift/web/app.js ADAPTER_PRESETS — keep both in step.
PRESETS: dict[str, dict[str, Any]] = {
    # quick is "moderate", not "light": light's 8% per-step draw yields ~2
    # perturbations on a 30-step horizon and the planner's floor is 1 — too
    # thin to call a smoke test. Moderate gives ~5, capped at 4, still free.
    "quick": dict(intensity="moderate", max_perturbations=4, judge="off",
                  divergence_mode="exact", baseline_rollouts=1, perturbation_rollouts=1,
                  max_judge_calls=0),
    "balanced": dict(intensity="aggressive", max_perturbations=6, judge="openai",
                     divergence_mode="tiered", baseline_rollouts=3, perturbation_rollouts=1,
                     max_judge_calls=10),
    "thorough": dict(intensity="aggressive", max_perturbations=12, judge="openai",
                     divergence_mode="tiered", baseline_rollouts=5, perturbation_rollouts=2,
                     max_judge_calls=25),
    "exhaustive": dict(intensity="exhaustive", max_perturbations=100, judge="openai",
                       divergence_mode="tiered", baseline_rollouts=5, perturbation_rollouts=3,
                       max_judge_calls=50),
}

SIMPLE_RULES = (
    "crash", "recursion_limit", "diverge", "intermittent", "finding",
    "baseline_finding", "guideline", "judge",
)
#: Rules that compare against a previous result (evaluate(previous=...)).
AGAINST_RULES = ("new_finding", "new_crash", "new_event_crash", "regression")
RATE_RULES = ("max_crash_rate", "max_diverge_rate")
#: Rules that take a whole number: `max_tokens=<N>`.
COUNT_RULES = ("max_tokens",)
#: Rules that take a non-negative amount: `max_cost=<USD>`.
AMOUNT_RULES = ("max_cost",)


@dataclass
class Violation:
    rule: str
    summary: str
    # Which perturbations (event names) triggered it; empty for baseline-only rules.
    perturbations: list[str] = field(default_factory=list)
    # True when the unperturbed baseline run contributed to the violation
    # (baseline_crashed, baseline_finding, or a finding/guideline/judge rule
    # that counted baseline findings). JUnit output attributes it there.
    baseline: bool = False


@dataclass
class GateReport:
    rules: list[str]
    violations: list[Violation]
    n_perturbations: int
    # Informational lines (e.g. regression rules skipped for want of a
    # previous result). Never affect pass/fail.
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.violations

    def lines(self) -> list[str]:
        notes = [f"gate: note — {n}" for n in self.notes]
        if not self.rules:
            return ["gate: no rules given — nothing to fail on (use --fail-on)"]
        if self.passed:
            return notes + [f"gate: PASS ({len(self.rules)} rule(s), {self.n_perturbations} perturbation(s))"]
        out = notes + [f"gate: FAIL — {len(self.violations)} rule(s) violated"]
        for v in self.violations:
            out.append(f"  [{v.rule}] {v.summary}")
            for name in v.perturbations[:8]:
                out.append(f"      - {name}")
            if len(v.perturbations) > 8:
                out.append(f"      … and {len(v.perturbations) - 8} more")
        return out


def parse_rules(specs: list[str] | None) -> list[str]:
    """Normalise `--fail-on` values: comma-separated lists, whitespace, and
    validate every rule name. Raises ValueError with the offending token."""
    rules: list[str] = []
    for spec in specs or []:
        for raw in str(spec).split(","):
            tok = raw.strip()
            if not tok:
                continue
            _validate_rule(tok)
            if tok not in rules:
                rules.append(tok)
    return rules


def _validate_rule(tok: str) -> None:
    if tok in SIMPLE_RULES or tok in AGAINST_RULES:
        return
    if tok.startswith("finding:") and tok[len("finding:"):].strip():
        return
    for rate in RATE_RULES:
        if tok.startswith(rate + "="):
            try:
                v = float(tok.split("=", 1)[1])
            except ValueError:
                raise ValueError(f"{tok!r}: expected a number after '='") from None
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{tok!r}: rate must be between 0 and 1")
            return
    for amount in AMOUNT_RULES:
        if tok.startswith(amount + "="):
            try:
                v = float(tok.split("=", 1)[1].lstrip("$"))
            except ValueError:
                raise ValueError(f"{tok!r}: expected an amount in USD after '='") from None
            if v < 0:
                raise ValueError(f"{tok!r}: amount cannot be negative")
            return
    for count in COUNT_RULES:
        if tok.startswith(count + "="):
            raw = tok.split("=", 1)[1].replace("_", "")
            if not raw.isdigit() or int(raw) <= 0:
                raise ValueError(f"{tok!r}: expected a positive whole number after '='")
            return
    raise ValueError(
        f"unknown gate rule {tok!r}; valid: {', '.join(SIMPLE_RULES + AGAINST_RULES)}, finding:<type>, "
        f"{', '.join(r + '=<0..1>' for r in RATE_RULES)}, {', '.join(r + '=<N>' for r in COUNT_RULES)}, "
        f"{', '.join(r + '=<USD>' for r in AMOUNT_RULES)}"
    )


def _run_tokens(shaped: dict[str, Any]) -> int | None:
    """Total tokens of a shaped result: its `token_usage`, else summed from
    the baseline and every rollout's trace. None when nothing recorded any."""
    top = shaped.get("token_usage")
    if isinstance(top, dict) and top.get("total_tokens") is not None:
        return int(top["total_tokens"])
    from drift.adapters.usage import add_usage, run_usage

    total = run_usage((shaped.get("baseline") or {}).get("trace"))
    for p in shaped.get("perturbations") or []:
        if p.get("fault_fired") is False:
            continue
        for r in [p, *(p.get("rollouts") or [])]:
            total = add_usage(total, run_usage(r.get("trace")))
    return int(total["total_tokens"]) if total else None


def is_inconclusive(p: dict) -> bool:
    """A shaped perturbation whose run the model provider lost. Files from
    before 2026-12-04 lack the `inconclusive` key; the crash class says it."""
    if "inconclusive" in p:
        return bool(p.get("inconclusive"))
    return bool(p.get("crashed")) and p.get("crash_class") == "provider_error"


def _finding_types(findings: list[dict] | None) -> list[str]:
    return [str(f.get("failure_type", "")) for f in (findings or [])]


def evaluate(shaped: dict[str, Any], rules: list[str], previous: dict[str, Any] | None = None) -> GateReport:
    """Apply `rules` to a shaped result dict (web/CLI JSON shape). `previous`
    is an earlier shaped result for the new_finding / new_crash / regression
    rules; without it those rules are skipped with a note."""
    every: list[dict] = list(shaped.get("perturbations") or [])
    # A model / control-flow fault the baseline gave no place to land was
    # never run. It is not a perturbation the graph survived: leave it out
    # of every count and rate (it would dilute max_crash_rate), and do not
    # let a run where nothing landed pass.
    applied = [p for p in every if p.get("fault_fired") is not False]
    not_applied = len(every) - len(applied)
    # Lost to the model provider (ADR-0016): not a result about the graph.
    lost = [p for p in applied if is_inconclusive(p)]
    perts = [p for p in applied if not is_inconclusive(p)]
    baseline: dict = dict(shaped.get("baseline") or {})
    n = len(perts)
    violations: list[Violation] = []
    if rules and lost:
        kinds = sorted({str(p.get("error_type") or "error") for p in lost})
        violations.append(Violation(
            "provider_error",
            f"{len(lost)} perturbation(s) could not be tested: the model provider failed "
            f"({', '.join(kinds)}). Not a result about the graph; rerun (lower --concurrency, "
            "or check the API key)",
            [str(p.get("event_name", "?")) for p in lost],
        ))
    if rules and n == 0 and not lost:
        violations.append(Violation(
            "no_perturbations",
            (f"none of the {not_applied} scheduled fault(s) could be applied to this run, so nothing was tested"
             if not_applied else
             "the run scheduled no perturbations, so nothing was tested — raise the intensity "
             "(the quick preset is 'light', which can sample zero patterns on a one-field schema) "
             "or pass --max-perturbations"),
        ))
    if rules and baseline.get("crashed"):
        violations.append(Violation(
            "baseline_crashed",
            f"the unperturbed run itself crashed ({baseline.get('error_type') or 'error'}: "
            f"{str(baseline.get('error') or '')[:120]}) — no comparison is possible",
            baseline=True,
        ))

    skipped_tokens = False
    cost_notes: list[str] = []

    def names(pred) -> list[str]:
        return [str(p.get("event_name", "?")) for p in perts if pred(p)]

    for rule in rules:
        if rule == "crash":
            hit = names(lambda p: p.get("crashed"))
            if hit:
                violations.append(Violation(rule, f"{len(hit)}/{n} perturbation(s) crashed", hit))
        elif rule == "recursion_limit":
            hit = names(lambda p: p.get("crashed") and p.get("crash_class") == "recursion_limit")
            if hit:
                violations.append(Violation(rule, f"{len(hit)}/{n} perturbation(s) looped to the recursion limit", hit))
        elif rule == "diverge":
            hit = names(lambda p: p.get("diverged") and not p.get("crashed"))
            if hit:
                violations.append(Violation(rule, f"{len(hit)}/{n} perturbation(s) diverged", hit))
        elif rule == "intermittent":
            hit = names(lambda p: p.get("is_intermittent"))
            if hit:
                violations.append(Violation(
                    rule, f"{len(hit)}/{n} perturbation(s) gave different outcomes across rollouts", hit,
                ))
        elif rule == "finding":
            hit = names(lambda p: _finding_types(p.get("coordination_findings")))
            base = _finding_types(baseline.get("coordination_findings"))
            if hit or base:
                total = sum(len(p.get("coordination_findings") or []) for p in perts) + len(base)
                summary = f"{total} coordination finding(s)"
                if base:
                    summary += f" ({len(base)} on the unperturbed baseline)"
                violations.append(Violation(rule, summary, hit, baseline=bool(base)))
        elif rule.startswith("finding:"):
            want = rule[len("finding:"):].strip()
            hit = names(lambda p: want in _finding_types(p.get("coordination_findings")))
            in_base = want in _finding_types(baseline.get("coordination_findings"))
            if hit or in_base:
                where = f"{len(hit)}/{n} perturbation(s)" + (" and the baseline" if in_base else "")
                violations.append(Violation(rule, f"{want} fired on {where}", hit, baseline=in_base))
        elif rule == "baseline_finding":
            base = _finding_types(baseline.get("coordination_findings"))
            if base:
                violations.append(Violation(
                    rule, f"detector(s) fired on the unperturbed run: {', '.join(sorted(set(base)))}",
                    baseline=True,
                ))
        elif rule == "guideline":
            def _gl(findings: list[dict] | None) -> list[str]:
                return [t for t in _finding_types(findings) if t.startswith("guideline:")]
            hit = names(lambda p: _gl(p.get("coordination_findings")))
            base = _gl(baseline.get("coordination_findings"))
            if hit or base:
                ids = sorted({t.split(":", 1)[1] for p in perts for t in _gl(p.get("coordination_findings"))}
                             | {t.split(":", 1)[1] for t in base})
                where = f"{len(hit)}/{n} perturbation(s)" + (" and the baseline" if base else "")
                violations.append(Violation(rule, f"guideline rule(s) {', '.join(ids)} violated on {where}", hit,
                                            baseline=bool(base)))
        elif rule == "judge":
            hit = names(lambda p: p.get("judge_findings"))
            base = baseline.get("judge_findings") or []
            if hit or base:
                violations.append(Violation(rule, f"{shaped.get('n_judge_findings', len(hit) + len(base))} judge finding(s)", hit,
                                            baseline=bool(base)))
        elif rule.startswith("max_crash_rate="):
            limit = float(rule.split("=", 1)[1])
            hit = names(lambda p: p.get("crashed"))
            rate = len(hit) / n if n else 0.0
            if rate > limit:
                violations.append(Violation(rule, f"crash rate {rate:.0%} > {limit:.0%}", hit))
        elif rule.startswith("max_diverge_rate="):
            limit = float(rule.split("=", 1)[1])
            hit = names(lambda p: p.get("diverged") and not p.get("crashed"))
            rate = len(hit) / n if n else 0.0
            if rate > limit:
                violations.append(Violation(rule, f"divergence rate {rate:.0%} > {limit:.0%}", hit))
        elif rule.startswith("max_tokens="):
            limit = int(rule.split("=", 1)[1].replace("_", ""))
            used = _run_tokens(shaped)
            if used is None:
                skipped_tokens = True
            elif used > limit:
                violations.append(Violation(rule, f"the run used {used:,} tokens > {limit:,}"))
        elif rule.startswith("max_cost="):
            limit = float(rule.split("=", 1)[1].lstrip("$"))
            cost = shaped.get("cost")
            if not isinstance(cost, dict):
                cost_notes.append("max_cost skipped — the result has no cost; run with --price-table")
            else:
                if cost.get("unpriced_models"):
                    cost_notes.append(f"cost leaves out {', '.join(cost['unpriced_models'])} "
                                      "(not in the price table), so it is a floor")
                if cost.get("unattributed_tokens"):
                    cost_notes.append(f"{cost['unattributed_tokens']:,} tokens had no model name and are not costed")
                if float(cost.get("usd") or 0) > limit:
                    violations.append(Violation(rule, f"the run cost ${float(cost['usd']):.4f} > ${limit:.4f}"))
    notes: list[str] = list(cost_notes)
    if skipped_tokens:
        notes.append("max_tokens skipped — no run recorded token usage (an invoke-only graph, "
                     "or a model integration that does not report usage_metadata)")
    if not_applied and rules:
        notes.append(f"{not_applied} scheduled fault(s) could not be applied to this run (nowhere to land) "
                     f"and are left out of every count and rate; {n} were tested")
    against = [r for r in rules if r in AGAINST_RULES]
    if against and previous is None:
        notes.append(f"{', '.join(against)} skipped — no previous result to compare against (--against)")
    elif against:
        violations.extend(_against_violations(shaped, previous, against))
        unseen = _unseen_crashes(shaped, previous)
        if unseen and "new_crash" in against and "new_event_crash" not in against:
            notes.append(f"{len(unseen)} crashing perturbation(s) did not exist in the previous result, so new_crash "
                         f"could not judge them ({', '.join(unseen[:3])}{', …' if len(unseen) > 3 else ''}); "
                         "add new_event_crash to fail on them")
    return GateReport(rules=list(rules), violations=violations, n_perturbations=n, notes=notes)


def _unseen_crashes(shaped: dict, previous: dict) -> list[str]:
    """Crashing perturbations whose event name the previous result never ran."""
    before = {str(p.get("event_name")) for p in previous.get("perturbations") or []}
    return [str(p.get("event_name")) for p in shaped.get("perturbations") or []
            if p.get("crashed") and not is_inconclusive(p) and str(p.get("event_name")) not in before]


def _against_violations(shaped: dict, previous: dict, rules: list[str]) -> list[Violation]:
    from drift.regression import compare, snapshot_from_shaped

    sig = str(shaped.get("graph_name") or "graph")
    cur = snapshot_from_shaped(shaped, sig, timestamp=1.0)
    prev = snapshot_from_shaped(previous, sig, timestamp=0.0)
    out: list[Violation] = []
    perts = list(shaped.get("perturbations") or [])
    if "new_finding" in rules:
        new = sorted(set(cur.coordination_finding_types) - set(prev.coordination_finding_types))
        if new:
            hit = [str(p.get("event_name", "?")) for p in perts
                   if set(_finding_types(p.get("coordination_findings"))) & set(new)]
            in_base = bool(set(_finding_types((shaped.get("baseline") or {}).get("coordination_findings"))) & set(new))
            out.append(Violation("new_finding", f"finding type(s) not in the previous run: {', '.join(new)}",
                                 hit, baseline=in_base))
    if "new_crash" in rules:
        before = {str(p.get("event_name")): bool(p.get("crashed")) for p in previous.get("perturbations") or []}
        hit = [str(p.get("event_name")) for p in perts
               if p.get("crashed") and not is_inconclusive(p) and before.get(str(p.get("event_name"))) is False]
        base_new = bool((shaped.get("baseline") or {}).get("crashed")) and not (previous.get("baseline") or {}).get("crashed")
        if hit or base_new:
            what = f"{len(hit)} perturbation(s) crash that ran clean before" if hit else ""
            if base_new:
                what = (what + " and " if what else "") + "the baseline now crashes"
            out.append(Violation("new_crash", what, hit, baseline=base_new))
    if "new_event_crash" in rules:
        hit = _unseen_crashes(shaped, previous)
        if hit:
            out.append(Violation("new_event_crash",
                                 f"{len(hit)} perturbation(s) not in the previous result crash", hit))
    if "regression" in rules:
        rep = compare(cur, [prev])
        bad = [f.summary for f in rep.flags if f.severity in ("crash", "regression")]
        if bad:
            out.append(Violation("regression", "; ".join(bad), baseline=cur.baseline_crashed and not prev.baseline_crashed))
    return out


__all__ = ["AGAINST_RULES", "AMOUNT_RULES", "COUNT_RULES", "PRESETS", "GateReport", "Violation", "evaluate", "parse_rules"]
