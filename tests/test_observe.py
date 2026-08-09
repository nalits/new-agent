from unittest.mock import MagicMock

import pytest

from news_agent.errors import LLMResponseError
from news_agent.lib.observe import (
    flush,
    get_langfuse_client,
    invoke_bedrock_converse,
    langfuse_enabled,
)
from news_agent.lib.result import TokenUsage


class FakeBedrockClient:
    def __init__(self, response: dict[str, object] | Exception) -> None:
        self.response = response
        self.calls: list[dict[str, object]] = []

    def converse(self, **kwargs: object) -> dict[str, object]:
        self.calls.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _text_response(text: str) -> dict[str, object]:
    return {
        "output": {"message": {"content": [{"type": "text", "text": text}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 10, "outputTokens": 20, "totalTokens": 30},
        "metrics": {"latencyMs": 50},
    }


def _enable_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://fuse.nalits.com")


def test_langfuse_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    assert langfuse_enabled() is False


def test_langfuse_enabled_when_all_set(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_langfuse(monkeypatch)
    fake_cls = MagicMock()
    monkeypatch.setattr("langfuse.Langfuse", fake_cls)
    assert langfuse_enabled() is True
    fake_cls.assert_called_once_with(
        secret_key="sk-test",
        public_key="pk-test",
        base_url="https://fuse.nalits.com",
    )


def test_get_langfuse_client_uses_config(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_langfuse(monkeypatch)
    fake_cls = MagicMock()
    monkeypatch.setattr("langfuse.Langfuse", fake_cls)
    assert get_langfuse_client() is fake_cls.return_value


def test_flush_without_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    flush()


def test_flush_with_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_langfuse(monkeypatch)
    client = MagicMock()
    monkeypatch.setattr("news_agent.lib.observe.get_langfuse_client", lambda: client)
    flush()
    client.flush.assert_called_once()


def test_invoke_bedrock_without_langfuse(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    bedrock = FakeBedrockClient(_text_response("The summary."))

    with caplog.at_level("INFO", logger="news_agent"):
        result = invoke_bedrock_converse(
            bedrock,
            model_id="nvidia.nemotron-nano-9b-v2",
            system_prompt="Be concise.",
            user_prompt="Article text",
            messages=[{"role": "user", "content": [{"text": "Article text"}]}],
        )

    assert result.text == "The summary."
    assert result.usage == TokenUsage(input_tokens=10, output_tokens=20, total_tokens=30)
    assert "invoking bedrock converse" in caplog.text
    assert "bedrock converse completed" in caplog.text
    assert bedrock.calls[0]["modelId"] == "nvidia.nemotron-nano-9b-v2"


def test_invoke_bedrock_without_langfuse_propagates_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    bedrock = FakeBedrockClient(RuntimeError("throttled"))

    with pytest.raises(RuntimeError, match="throttled"):
        invoke_bedrock_converse(
            bedrock,
            model_id="nvidia.nemotron-nano-9b-v2",
            system_prompt="Be concise.",
            user_prompt="Article text",
            messages=[{"role": "user", "content": [{"text": "Article text"}]}],
        )


def test_invoke_bedrock_with_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_langfuse(monkeypatch)
    generation = MagicMock()
    generation.__enter__.return_value = generation
    generation.__exit__.return_value = None
    client = MagicMock()
    client.start_as_current_observation.return_value = generation
    monkeypatch.setattr("news_agent.lib.observe.get_langfuse_client", lambda: client)
    bedrock = FakeBedrockClient(_text_response("The summary."))

    result = invoke_bedrock_converse(
        bedrock,
        model_id="nvidia.nemotron-nano-9b-v2",
        system_prompt="Be concise.",
        user_prompt="Article text",
        messages=[{"role": "user", "content": [{"text": "Article text"}]}],
    )

    assert result.text == "The summary."
    assert len(bedrock.calls) == 1
    client.start_as_current_observation.assert_called_once_with(
        as_type="generation",
        name="bedrock-converse",
        model="nvidia.nemotron-nano-9b-v2",
        input={"system": "Be concise.", "user": "Article text"},
    )
    generation.update.assert_called_once_with(
        output="The summary.",
        usage_details={"input": 10, "output": 20, "total": 30},
        metadata={"stop_reason": "end_turn", "latency_ms": 50},
    )


def test_invoke_bedrock_langfuse_records_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_langfuse(monkeypatch)
    generation = MagicMock()
    generation.__enter__.return_value = generation
    generation.__exit__.return_value = None
    client = MagicMock()
    client.start_as_current_observation.return_value = generation
    monkeypatch.setattr("news_agent.lib.observe.get_langfuse_client", lambda: client)
    bedrock = FakeBedrockClient(RuntimeError("throttled"))

    with pytest.raises(RuntimeError, match="throttled"):
        invoke_bedrock_converse(
            bedrock,
            model_id="nvidia.nemotron-nano-9b-v2",
            system_prompt="Be concise.",
            user_prompt="Article text",
            messages=[{"role": "user", "content": [{"text": "Article text"}]}],
        )

    generation.update.assert_called_once_with(level="ERROR", status_message="throttled")


def test_invoke_bedrock_langfuse_records_parse_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_langfuse(monkeypatch)
    generation = MagicMock()
    generation.__enter__.return_value = generation
    generation.__exit__.return_value = None
    client = MagicMock()
    client.start_as_current_observation.return_value = generation
    monkeypatch.setattr("news_agent.lib.observe.get_langfuse_client", lambda: client)
    bedrock = FakeBedrockClient({"foo": "bar"})

    with pytest.raises(LLMResponseError):
        invoke_bedrock_converse(
            bedrock,
            model_id="model",
            system_prompt="sys",
            user_prompt="prompt",
            messages=[],
        )

    assert generation.update.call_args.kwargs["level"] == "ERROR"
