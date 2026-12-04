"""Target — supervisor of supervisors (langchain-ai/langgraph-supervisor-py).

The vendor README's "multi-level hierarchies" example: a top-level
supervisor routes between two teams, and each team is itself a
`create_supervisor` graph with its own workers:

    top_level_supervisor
      ├── research_team   (research_supervisor → research_expert, math_expert)
      └── writing_team    (writing_supervisor  → writer)

For drift this is the shape where root-checkpoint agent faults stop
reaching: research_expert hands its answer to research_supervisor inside
the research_team root step. Nested agent faults reach that edge by path,
e.g. `{agent: research_team/research_expert/agent, fault: agent_hijack}`
(the react worker's model node; see docs/design/nested_agent_faults.md).

Not registered in examples/targets/__init__.py: the registry takes genuine
third-party code only, and this module follows the README's pattern with
its own prompts and question. It exists to exercise nested agent faults
on the vendor's real hierarchical machinery, not as a validation target.
"""
from __future__ import annotations

from . import _tools

NAME = "hierarchical_teams"
DESCRIPTION = "top supervisor over a research team and a writing team (langgraph-supervisor README)"
TOPOLOGY = "hierarchical"
SOURCE = "langchain-ai/langgraph-supervisor-py (official) — README multi-level hierarchy"
REQUIRES = ["langgraph_supervisor", "langchain_openai", "langgraph"]
NEEDS_API_KEY = True
VISIBLE_TO_DRIFT = True
DEFAULT_QUERY = (
    "Find the population of Tokyo and of Paris, add them, and then write a two-sentence summary "
    "of the result."
)


def build(model: str = "gpt-4o-mini"):
    from langgraph.prebuilt import create_react_agent
    from langgraph_supervisor import create_supervisor

    from ._models import chat_model

    llm = chat_model(model)

    research_agent = create_react_agent(
        model=llm, tools=[_tools.web_search],
        prompt="You are a world-class researcher with access to web search. Do not do any math.",
        name="research_expert",
    )
    math_agent = create_react_agent(
        model=llm, tools=[_tools.add, _tools.multiply],
        prompt="You are a math expert. Always use one tool at a time.",
        name="math_expert",
    )
    research_team = create_supervisor(
        [research_agent, math_agent], model=llm, supervisor_name="research_supervisor",
        prompt="You manage a researcher and a math expert. Use research_expert for facts and "
               "math_expert for arithmetic.",
    ).compile(name="research_team")

    writer = create_react_agent(
        model=llm, tools=[_tools.summarize],
        prompt="You are a writer. Write short, plain summaries of the findings you are given.",
        name="writer",
    )
    writing_team = create_supervisor(
        [writer], model=llm, supervisor_name="writing_supervisor",
        prompt="You manage a writer. Hand writing tasks to writer.",
    ).compile(name="writing_team")

    top = create_supervisor(
        [research_team, writing_team], model=llm, supervisor_name="top_level_supervisor",
        prompt="You manage a research team and a writing team. Send fact-finding and arithmetic to "
               "research_team, and writing to writing_team.",
    )
    return top.compile(name="top_level_supervisor")


def initial_state(query: str = DEFAULT_QUERY) -> dict:
    return {"messages": [{"role": "user", "content": query}]}
