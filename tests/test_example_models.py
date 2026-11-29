"""examples/targets/_models.py: the example targets run on OpenAI or
Anthropic models; Claude models drop another agent's thinking block by
default, so shared-history multi-agent graphs run (see docs/checkpoint_chaos.md)."""

from __future__ import annotations

import pytest

pytest.importorskip("langchain_anthropic")
pytest.importorskip("langchain_openai")


def test_provider_and_key_follow_the_model_name():
    from examples.targets._models import api_key_env, provider

    assert provider("claude-haiku-5-5") == "anthropic" and api_key_env("claude-sonnet-5-5") == "ANTHROPIC_API_KEY"
    assert provider("gpt-4o-mini") == "openai" and api_key_env("gpt-4.1-mini") == "OPENAI_API_KEY"


def test_claude_models_drop_foreign_thinking_blocks_unless_told_not_to(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")
    from examples.targets import _models

    m = _models.chat_model("claude-haiku-5-5")
    assert m.thinking == {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
    assert m.betas == [_models.THINKING_BINDING_BETA]
    plain = _models.chat_model("claude-haiku-5-5", claude_thinking="default")
    assert not plain.thinking and not plain.betas
    monkeypatch.setattr(_models, "DEFAULT_CLAUDE_THINKING", "default")
    assert not _models.chat_model("claude-haiku-5-5").thinking
    with pytest.raises(ValueError):
        _models.chat_model("claude-haiku-5-5", claude_thinking="off")


def test_temperature_zero_is_not_sent_to_claude(monkeypatch):
    """Live 2026-11-29: create_react_agent(chat_model("claude-haiku-5-5",
    temperature=0)) crashed every run with a 400 ("`temperature` may only be
    set to 1 when thinking is enabled or in adaptive mode")."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-key")
    from examples.targets._models import chat_model

    for mode in ("drop_block", "default"):
        assert chat_model("claude-haiku-5-5", temperature=0, claude_thinking=mode).temperature is None
    assert chat_model("claude-haiku-5-5", temperature=1).temperature == 1
    assert chat_model("gpt-4o-mini", temperature=0).temperature == 0


def test_openai_models_are_unchanged(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-key")
    from langchain_openai import ChatOpenAI

    from examples.targets._models import chat_model

    m = chat_model("gpt-4o-mini")
    assert isinstance(m, ChatOpenAI) and m.model_name == "gpt-4o-mini"
