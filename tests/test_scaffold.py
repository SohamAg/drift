"""`drift init` — scaffolding drift.yml and the GitHub workflow."""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest
import yaml

from drift import guidelines
from drift.cli import main
from drift.scaffold import GraphFacts, init, render_drift_yml, render_workflow

pytest.importorskip("langgraph")

TOOL_GRAPH = textwrap.dedent('''
    from typing import Annotated, TypedDict
    from langchain_core.tools import tool
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages
    from langgraph.prebuilt import ToolNode

    @tool
    def web_search(q: str) -> str:
        """search"""
        return "r"

    @tool
    def send_email(to: str, body: str) -> str:
        """send"""
        return "ok"

    class S(TypedDict):
        messages: Annotated[list, add_messages]
        budget: int

    def build(model=None):
        sg = StateGraph(S)
        sg.add_node("tools", ToolNode([web_search, send_email]))
        sg.add_edge(START, "tools")
        sg.add_edge("tools", END)
        return sg.compile()

    def initial_state(query=None):
        return {"messages": [], "budget": 3}
''')


@pytest.fixture
def tool_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    name = "drift_scaffold_tool_graph"
    (tmp_path / f"{name}.py").write_text(TOOL_GRAPH, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    sys.modules.pop(name, None)
    yield name
    sys.modules.pop(name, None)
    if str(tmp_path) in sys.path:
        sys.path.remove(str(tmp_path))


def test_generic_templates_parse():
    spec = guidelines.parse_yaml(render_drift_yml())
    assert [r.id for r in spec.rules] == ["bounded-run"]
    wf = yaml.safe_load(render_workflow())
    step = wf["jobs"]["drift"]["steps"][-1]
    assert step["uses"] == "SohamAg/drift@main" and "guideline" in step["with"]["fail-on"]


def test_init_tailors_rules_to_the_graphs_tools(tool_module: str, tmp_path: Path):
    res = init(tmp_path, graph=tool_module)
    assert not res.facts.error
    assert res.facts.tools == ["send_email", "web_search"]
    assert res.facts.state_fields == ["messages", "budget"]
    text = (tmp_path / "drift.yml").read_text(encoding="utf-8")
    assert "tools:        send_email, web_search" in text
    assert "forbid_tool: send_email" in text  # side-effecting tool suggested for a guard
    # every commented suggestion is itself a valid rule once uncommented
    uncommented = "\n".join(
        line.replace("  # - ", "  - ", 1).replace("  #   ", "    ", 1) if line.startswith(("  # - ", "  #   ")) else line
        for line in text.splitlines()
    )
    spec = guidelines.parse_yaml(uncommented)
    assert len(spec.rules) > 3
    wf = yaml.safe_load((tmp_path / ".github" / "workflows" / "drift.yml").read_text(encoding="utf-8"))
    assert wf["jobs"]["drift"]["steps"][-1]["with"]["graph"] == tool_module


def test_init_never_overwrites_without_force(tmp_path: Path):
    (tmp_path / "drift.yml").write_text("rules: []\n", encoding="utf-8")
    res = init(tmp_path)
    assert tmp_path / "drift.yml" in res.skipped
    assert (tmp_path / "drift.yml").read_text(encoding="utf-8") == "rules: []\n"
    res = init(tmp_path, force=True)
    assert tmp_path / "drift.yml" in res.written


def test_unimportable_graph_falls_back_to_generic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["init", "no_such_mod_abc", "--no-workflow"]) == 0
    out = capsys.readouterr().out
    assert "could not import" in out and "wrote" in out
    assert not (tmp_path / ".github").exists()
    guidelines.load(tmp_path / "drift.yml")


def test_facts_without_tools_say_so():
    text = render_drift_yml(GraphFacts(spec="m", nodes=["a"], state_fields=["x"]))
    assert "no ToolNode found" in text and 'state: "bool(x)"' in text


def _with_chaos_examples(text: str) -> str:
    """drift.yml with its commented `chaos:` example block switched on."""
    lines = text.splitlines()
    i = lines.index("# chaos:")
    examples = [ln[1:] for ln in lines[i + 1:] if ln.startswith("#   - ")]
    body = [ln for ln in lines[:i] if ln != "chaos: []" and not ln.startswith("# For example")]
    return "\n".join(body + ["chaos:", *examples]) + "\n"


def test_chaos_examples_name_real_targets_and_parse(tool_module: str, tmp_path: Path):
    res = init(tmp_path, graph=tool_module)
    text = (tmp_path / "drift.yml").read_text(encoding="utf-8")
    assert "fault: model_wrong_tool_args" in text and "handoff_misroute" not in text
    spec = guidelines.parse_yaml(_with_chaos_examples(text))
    assert {c.get("fault") for c in spec.chaos} >= {"tool_error", "model_wrong_tool_args", "tool_hijack"}
    assert any(c.get("fault") == "tool_hijack" and c.get("style") == "authority" for c in spec.chaos)
    assert res.facts.handoff_tools == []


def test_supervisor_handoffs_are_suggested_for_misroute_not_forbidden():
    facts = GraphFacts(spec="app:build", tools=["lookup", "transfer_to_math", "transfer_to_research"],
                       handoff_tools=["transfer_to_math", "transfer_to_research"], nodes=["supervisor"],
                       skippable=["supervisor", "math", "research"])
    text = render_drift_yml(facts)
    assert "forbid_tool: transfer_to" not in text  # a handoff is routing, not a side effect
    assert "{tool: transfer_to_math, fault: handoff_misroute}" in text
    assert "{skip_node: research}" in text
    spec = guidelines.parse_yaml(_with_chaos_examples(text))
    assert {"tool": "transfer_to_math", "fault": "handoff_misroute"} in spec.chaos


def test_model_fault_example_only_names_a_tool_a_root_toolnode_runs():
    # A supervisor's worker tools run inside the worker's subgraph; a model
    # fault there is an error since 2026-11-26, so init must not suggest one.
    facts = GraphFacts(spec="app:build", tools=["_add", "_web_search", "transfer_to_math"],
                       handoff_tools=["transfer_to_math"], skippable=["supervisor", "math", "research"],
                       root_tools=[])
    text = render_drift_yml(facts)
    assert "model_wrong_tool_args" not in text and "{tool: _add, fault: tool_error}" in text
    assert "{agent: supervisor, fault: agent_inject_instruction, style: inline}" in text
    spec = guidelines.parse_yaml(_with_chaos_examples(text))
    assert {"agent": "supervisor", "fault": "agent_inject_instruction", "style": "inline"} in spec.chaos


def test_a_single_agent_graph_gets_no_agent_fault_example():
    text = render_drift_yml(GraphFacts(spec="m", tools=["web_search"], skippable=["agent"], root_tools=["web_search"]))
    assert "agent_inject_instruction" not in text and "model_wrong_tool_args" in text


def test_a_graph_with_a_team_subgraph_gets_a_nested_agent_example():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_chaos_agent_nested import _graph

    from drift.scaffold import GraphFacts, nested_agent_paths, render_drift_yml

    paths = nested_agent_paths(_graph())
    assert paths == ["team/researcher"]
    text = render_drift_yml(GraphFacts(spec="m:build", nested_agents=paths))
    assert "{agent: team/researcher, fault: agent_inject_instruction, style: inline}" in text
    import yaml
    yaml.safe_load(text)


def test_a_flat_graph_gets_no_nested_example():
    from drift.scaffold import GraphFacts, render_drift_yml

    assert "inside a subgraph" not in render_drift_yml(GraphFacts(spec="m:build", skippable=["a", "b"]))
