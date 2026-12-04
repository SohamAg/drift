"""drift.pricing: tokens to dollars from a user-supplied table."""
from __future__ import annotations

import json
from typing import Annotated, TypedDict

import pytest
from langgraph.graph.message import add_messages

from drift.pricing import PriceTableError, cost_of, load_price_table, price_for, validate_price_table

TABLE = {
    "gpt-4o-mini*": {"input": 0.15, "output": 0.60},
    "gpt-4o*": {"input": 2.50, "output": 10.0},
    "claude-haiku-5-5": {"input": 1.0, "output": 5.0},
}


class _S(TypedDict):
    messages: Annotated[list, add_messages]
    topic: str


def _u(inp, out, model=None):
    u = {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out, "calls": 1}
    if model:
        u["models"] = {model: dict(u)}
    return u


def test_exact_key_then_longest_prefix():
    assert price_for("claude-haiku-5-5", TABLE)["input"] == 1.0
    assert price_for("gpt-4o-mini-2024-07-18", TABLE)["input"] == 0.15   # not gpt-4o*
    assert price_for("gpt-4o-2024-08-06", TABLE)["input"] == 2.50
    assert price_for("claude-opus-5-5", TABLE) is None


def test_cost_per_million_tokens():
    c = cost_of(_u(1_000_000, 100_000, "gpt-4o-mini-2024-07-18"), TABLE)
    assert c["usd"] == pytest.approx(0.15 + 0.06)
    assert c["unpriced_models"] == [] and c["unattributed_tokens"] == 0


def test_unpriced_and_unattributed_tokens_are_reported_not_guessed():
    u = _u(1000, 0, "claude-opus-5-5")
    c = cost_of(u, TABLE)
    assert c["usd"] == 0 and c["unpriced_models"] == ["claude-opus-5-5"]
    c = cost_of(_u(500, 500), TABLE)                      # no model name recorded
    assert c["unattributed_tokens"] == 1000
    assert cost_of(None, TABLE) is None


def test_table_validation(tmp_path):
    for bad in ({}, [], {"m": {"input": 1}}, {"m": {"input": "x", "output": 1}}, {"m": {"input": -1, "output": 1}}):
        with pytest.raises(PriceTableError):
            validate_price_table(bad)
    p = tmp_path / "prices.yml"
    p.write_text("gpt-4o-mini*: {input: 0.15, output: 0.6}\n", encoding="utf-8")
    assert load_price_table(p) == {"gpt-4o-mini*": {"input": 0.15, "output": 0.6}}
    j = tmp_path / "prices.json"
    j.write_text(json.dumps(TABLE), encoding="utf-8")
    assert load_price_table(j)["gpt-4o*"]["output"] == 10.0


# ---- gate and CLI ------------------------------------------------------------

def _shaped_with_cost(usd, unpriced=(), unattributed=0):
    return {"graph_name": "g", "baseline": {}, "perturbations": [{"event_name": "p", "fault_fired": None}],
            "cost": {"usd": usd, "by_model": {}, "unpriced_models": list(unpriced),
                     "unattributed_tokens": unattributed}}


def test_max_cost_rule():
    from drift.gate import evaluate, parse_rules

    assert parse_rules(["max_cost=0.50", "max_cost=$2"]) == ["max_cost=0.50", "max_cost=$2"]
    for bad in ("max_cost=", "max_cost=-1", "max_cost=cheap"):
        with pytest.raises(ValueError):
            parse_rules([bad])
    rep = evaluate(_shaped_with_cost(0.7), ["max_cost=0.5"])
    assert not rep.passed and "$0.7000 > $0.5000" in rep.violations[0].summary
    assert evaluate(_shaped_with_cost(0.4), ["max_cost=$0.5"]).passed


def test_max_cost_notes_what_it_could_not_price():
    from drift.gate import evaluate

    rep = evaluate(_shaped_with_cost(0.1, unpriced=["claude-opus-5-5"], unattributed=300), ["max_cost=1"])
    assert rep.passed
    assert any("claude-opus-5-5" in n and "floor" in n for n in rep.notes)
    assert any("300 tokens had no model name" in n for n in rep.notes)
    shaped = _shaped_with_cost(0.1)
    del shaped["cost"]
    rep = evaluate(shaped, ["max_cost=1"])
    assert rep.passed and any("--price-table" in n for n in rep.notes)


def test_shaped_cost_and_markdown_line():
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.graph import END, START, StateGraph

    from drift.adapters.langgraph import drift_test
    from drift.adapters.serialize import shape_adapter_result
    from drift.ci_output import to_markdown
    from drift.gate import evaluate

    def node(state):
        return {"messages": [AIMessage(
            content="ok", usage_metadata={"input_tokens": 600_000, "output_tokens": 100_000, "total_tokens": 700_000},
            response_metadata={"model_name": "gpt-4o-mini-2024-07-18"})]}

    g = StateGraph(_S)
    g.add_node("agent", node)
    g.add_edge(START, "agent")
    g.add_edge("agent", END)
    res = drift_test(graph=g.compile(), initial_state={"messages": [HumanMessage("hi")], "topic": "t"},
                     intensity="off")
    shaped = shape_adapter_result(res, graph_meta={"name": "g", "description": "", "agents": []}, seed=0,
                                  judge="off", judge_model=None, user_guidelines=[], price_table=TABLE)
    assert shaped["baseline_cost"]["usd"] == pytest.approx(0.6 * 0.15 + 0.1 * 0.60)
    assert "cost $0.1500" in to_markdown(shaped, evaluate(shaped, []))
    plain = shape_adapter_result(res, graph_meta={"name": "g", "description": "", "agents": []}, seed=0,
                                 judge="off", judge_model=None, user_guidelines=[])
    assert "cost" not in plain


def test_cli_rejects_a_bad_price_table_before_running(tmp_path):
    from drift.cli import main

    bad = tmp_path / "p.yml"
    bad.write_text("gpt-4o-mini: {input: 1}\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        main(["run", "--target", "anything", "--price-table", str(bad)])
    assert "--price-table" in str(e.value)
