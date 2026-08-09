import pytest

from news_agent.config import (
    DEFAULT_LLM_MODEL_ID,
    DEFAULT_LLM_PROVIDER,
    get_llm_model_id,
    get_llm_provider,
)


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL_ID", raising=False)
    assert get_llm_provider() == DEFAULT_LLM_PROVIDER
    assert get_llm_model_id() == DEFAULT_LLM_MODEL_ID


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL_ID", "us.openai.gpt-custom")
    assert get_llm_provider() == "openai"
    assert get_llm_model_id() == "us.openai.gpt-custom"
