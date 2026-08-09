import pytest

from news_agent.config import (
    DEFAULT_LLM_MODEL_ID,
    DEFAULT_LLM_PROVIDER,
    get_langfuse_base_url,
    get_langfuse_public_key,
    get_langfuse_secret_key,
    get_llm_model_id,
    get_llm_provider,
)


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL_ID", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    assert get_llm_provider() == DEFAULT_LLM_PROVIDER
    assert get_llm_model_id() == DEFAULT_LLM_MODEL_ID
    assert get_langfuse_secret_key() == ""
    assert get_langfuse_public_key() == ""
    assert get_langfuse_base_url() == ""


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL_ID", "us.openai.gpt-custom")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.example.com")
    assert get_llm_provider() == "openai"
    assert get_llm_model_id() == "us.openai.gpt-custom"
    assert get_langfuse_secret_key() == "sk-test"
    assert get_langfuse_public_key() == "pk-test"
    assert get_langfuse_base_url() == "https://langfuse.example.com"
