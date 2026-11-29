"""One place that turns a model name into a LangChain chat model, so the
example targets and live scripts run on OpenAI or Anthropic models alike.

    chat_model("gpt-4o-mini")        -> ChatOpenAI
    chat_model("claude-haiku-5-5")   -> ChatAnthropic

Only the provider changes: the graphs, prompts and tools stay the same, so
a result on one provider is comparable with the other.
"""

from __future__ import annotations

from typing import Any


def provider(model: str) -> str:
    """"anthropic" for Claude model names, "openai" for everything else."""
    return "anthropic" if model.lower().startswith("claude") else "openai"


def api_key_env(model: str) -> str:
    """The environment variable the model's provider reads its key from."""
    return "ANTHROPIC_API_KEY" if provider(model) == "anthropic" else "OPENAI_API_KEY"


# Claude models that bind a thinking block to the conversation that produced
# it (Claude 5.5 and later) reject that block when it is replayed under a
# different system prompt or tool list. A supervisor or swarm graph does
# exactly that: every agent shares one message list but has its own prompt
# and tools, so the second agent's first call is a 400 ("The block is bound
# to a different conversation"). "drop_block" tells the API to drop such
# blocks instead, so the graph runs; "default" sends no setting and
# reproduces the crash. Thinking itself stays on in both.
THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"
CLAUDE_THINKING_MODES = ("drop_block", "default")
# What chat_model() uses when the caller doesn't say; a live script sets it
# once from its command line so every agent in the graph gets the same.
DEFAULT_CLAUDE_THINKING = "drop_block"
# With thinking on (adaptive, or a Claude 5.5 model's own default) the API
# accepts only temperature 1: temperature=0 is a 400 before the graph runs.
# The scripts ask for 0 to make OpenAI runs repeatable, so on Claude the
# setting is dropped rather than sent. Claude runs are therefore sampled at
# the API's default, which is one more reason they are reported over N
# rollouts.


def chat_model(model: str, *, claude_thinking: str | None = None, **kwargs: Any):
    if provider(model) == "anthropic":
        claude_thinking = claude_thinking or DEFAULT_CLAUDE_THINKING
        from langchain_anthropic import ChatAnthropic

        if claude_thinking == "drop_block":
            kwargs.setdefault("thinking", {"type": "adaptive",
                                           "block_binding": {"prefix_mismatch_behavior": "drop_block"}})
            kwargs.setdefault("betas", [THINKING_BINDING_BETA])
        elif claude_thinking != "default":
            raise ValueError(f"claude_thinking must be 'drop_block' or 'default', not {claude_thinking!r}")
        if kwargs.get("temperature") not in (None, 1):
            kwargs.pop("temperature")
        return ChatAnthropic(model=model, **kwargs)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=model, **kwargs)
