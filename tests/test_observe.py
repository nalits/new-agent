from unittest.mock import MagicMock

import pytest

from news_agent.lib.observe import (
    _langfuse_client,
    flush,
    langfuse_enabled,
    log_bedrock_call,
    log_result,
)


def test_langfuse_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    assert langfuse_enabled() is False


def test_langfuse_enabled_when_all_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.example.com")
    assert langfuse_enabled() is True


def test_log_bedrock_call_without_langfuse(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    with caplog.at_level("INFO", logger="news_agent"):
        log_bedrock_call(
            model_id="nvidia.nemotron-nano-9b-v2",
            system_prompt="Be concise.",
            user_prompt="Article text",
            output="The summary.",
        )
    assert "bedrock prompt" in caplog.text
    assert "bedrock invoke" in caplog.text
    assert "bedrock output" in caplog.text


def test_log_result(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO", logger="news_agent"):
        log_result("summary", "The summary.")
    assert "result mode=summary" in caplog.text
    assert "The summary." in caplog.text


def test_flush_without_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    flush()


def test_log_bedrock_call_with_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.example.com")

    generation = MagicMock()
    generation.__enter__.return_value = generation
    generation.__exit__.return_value = None
    client = MagicMock()
    client.start_as_current_observation.return_value = generation
    monkeypatch.setattr("news_agent.lib.observe._langfuse_client", lambda: client)

    log_bedrock_call(
        model_id="nvidia.nemotron-nano-9b-v2",
        system_prompt="Be concise.",
        user_prompt="Article text",
        output="The summary.",
    )

    client.start_as_current_observation.assert_called_once_with(
        as_type="generation",
        name="bedrock-converse",
        model="nvidia.nemotron-nano-9b-v2",
    )
    generation.update.assert_called_once_with(
        input={"system": "Be concise.", "user": "Article text"},
        output="The summary.",
    )


def test_langfuse_client_uses_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.example.com")
    fake_cls = MagicMock()
    monkeypatch.setattr("langfuse.Langfuse", fake_cls)
    _langfuse_client()
    fake_cls.assert_called_once_with(
        secret_key="sk-test",
        public_key="pk-test",
        base_url="https://langfuse.example.com",
    )


def test_flush_with_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.example.com")
    client = MagicMock()
    monkeypatch.setattr("news_agent.lib.observe._langfuse_client", lambda: client)
    flush()
    client.flush.assert_called_once()
