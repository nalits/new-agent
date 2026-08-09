from typing import Any

import pytest

from news_agent.enums import LLMProvider
from news_agent.errors import LLMResponseError, UnsupportedProviderError
from news_agent.lib.providers.base import BaseProvider
from news_agent.lib.providers.claude import ClaudeProvider
from news_agent.lib.providers.factory import create_provider
from news_agent.lib.providers.nvidia import NvidiaProvider
from news_agent.lib.providers.openai import OpenAIProvider
from news_agent.lib.providers.parsing import (
    extract_latency_ms,
    extract_stop_reason,
    extract_text,
    extract_usage,
    parse_json_response,
    parse_news_classification,
    parse_sentiment_response,
)
from news_agent.lib.result import TokenUsage


class FakeClient:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return self.response


def _text_response(text: str) -> dict[str, Any]:
    return {
        "output": {"message": {"content": [{"type": "text", "text": text}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 10, "outputTokens": 20, "totalTokens": 30},
        "metrics": {"latencyMs": 50},
    }


def test_claude_provider_invoke() -> None:
    client = FakeClient(_text_response("The summary."))
    provider = ClaudeProvider(model_id="anthropic.claude-3", client=client)

    result = provider.invoke("Be concise.", "Article text")

    assert result.text == "The summary."
    assert result.usage == TokenUsage(input_tokens=10, output_tokens=20, total_tokens=30)
    assert result.stop_reason == "end_turn"
    assert result.latency_ms == 50
    assert client.calls == [
        {
            "modelId": "anthropic.claude-3",
            "system": [{"text": "Be concise."}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Article text"}]}],
        }
    ]


def test_openai_provider_invoke() -> None:
    client = FakeClient(_text_response("The summary."))
    provider = OpenAIProvider(model_id="us.openai.gpt-4o", client=client)

    result = provider.invoke("Be concise.", "Article text")

    assert result.text == "The summary."
    assert client.calls[0]["messages"] == [{"role": "user", "content": "Article text"}]


def test_nvidia_provider_invoke() -> None:
    client = FakeClient(_text_response("The summary."))
    provider = NvidiaProvider(model_id="nvidia.nemotron-nano-9b-v2", client=client)

    result = provider.invoke("Be concise.", "Article text")

    assert result.text == "The summary."
    assert result.model_id == "nvidia.nemotron-nano-9b-v2"
    assert client.calls == [
        {
            "modelId": "nvidia.nemotron-nano-9b-v2",
            "system": [{"text": "Be concise."}],
            "messages": [{"role": "user", "content": [{"text": "Article text"}]}],
        }
    ]


def test_provider_is_abstract() -> None:
    with pytest.raises(TypeError):
        BaseProvider(model_id="model")  # type: ignore[abstract]


def test_parse_response_missing_text_content() -> None:
    client = FakeClient({"output": {"message": {"content": [{"type": "tool_use", "name": "f"}]}}})
    provider = ClaudeProvider(model_id="model", client=client)
    with pytest.raises(LLMResponseError, match="no text content"):
        provider.invoke("sys", "prompt")


def test_parse_response_missing_output() -> None:
    client = FakeClient({"foo": "bar"})
    provider = ClaudeProvider(model_id="model", client=client)
    with pytest.raises(LLMResponseError, match=r"missing 'output\.message\.content'"):
        provider.invoke("sys", "prompt")


def test_extract_text_handles_mixed_blocks() -> None:
    response = {
        "output": {
            "message": {"content": ["plain", {"type": "text", "text": "block"}, {"type": "other"}]}
        }
    }
    assert extract_text(response) == "plain\nblock"


def test_extract_usage_defaults_when_missing() -> None:
    assert extract_usage({}) == TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)


def test_extract_usage_computes_total_when_absent() -> None:
    usage = extract_usage({"usage": {"inputTokens": 4, "outputTokens": 6}})
    assert usage == TokenUsage(input_tokens=4, output_tokens=6, total_tokens=10)


def test_extract_usage_ignores_invalid_values() -> None:
    usage = extract_usage(
        {"usage": {"inputTokens": True, "outputTokens": -3, "totalTokens": "n/a"}}
    )
    assert usage == TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)


def test_extract_stop_reason_and_latency() -> None:
    assert extract_stop_reason({"stopReason": "max_tokens"}) == "max_tokens"
    assert extract_stop_reason({"stopReason": ""}) is None
    assert extract_stop_reason({}) is None
    assert extract_latency_ms({"metrics": {"latencyMs": 12}}) == 12
    assert extract_latency_ms({"metrics": {"latencyMs": -1}}) is None
    assert extract_latency_ms({}) is None


def test_parse_json_response_with_fence() -> None:
    assert parse_json_response('```json\n{"sentiment": "positive"}\n```') == {
        "sentiment": "positive"
    }


def test_parse_json_response_plain() -> None:
    assert parse_json_response('{"a": 1}') == {"a": 1}


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        '["not", "an", "object"]',
    ],
)
def test_parse_json_response_invalid(raw: str) -> None:
    with pytest.raises(LLMResponseError):
        parse_json_response(raw)


def test_parse_sentiment_response_valid() -> None:
    parsed = parse_sentiment_response(
        '{"sentiment": "neutral", "confidence": 1, "rationale": "Balanced coverage"}'
    )
    assert parsed.sentiment.value == "neutral"
    assert parsed.confidence == 1.0
    assert parsed.rationale == "Balanced coverage"


@pytest.mark.parametrize(
    "raw",
    [
        '{"sentiment": "mixed", "confidence": 0.5, "rationale": "Unclear"}',
        '{"sentiment": "positive", "confidence": true, "rationale": "ok"}',
        '{"sentiment": "positive", "confidence": 1.5, "rationale": "ok"}',
        '{"sentiment": "positive", "confidence": 0.5, "rationale": "  "}',
    ],
)
def test_parse_sentiment_response_invalid(raw: str) -> None:
    with pytest.raises(LLMResponseError):
        parse_sentiment_response(raw)


def test_parse_news_classification_valid() -> None:
    parsed = parse_news_classification(
        '{"is_news": true, "rationale": "Reports quarterly earnings"}'
    )
    assert parsed.is_news is True
    assert parsed.rationale == "Reports quarterly earnings"


@pytest.mark.parametrize(
    "raw",
    [
        '{"is_news": "yes", "rationale": "Unclear"}',
        '{"is_news": 1, "rationale": "ok"}',
        '{"is_news": true, "rationale": "  "}',
        '{"is_news": true, "rationale": 12}',
        '{"rationale": "missing flag"}',
    ],
)
def test_parse_news_classification_invalid(raw: str) -> None:
    with pytest.raises(LLMResponseError):
        parse_news_classification(raw)


def _patch_boto3_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "news_agent.lib.providers.base.boto3.client",
        lambda *args, **kwargs: object(),
    )


def test_create_provider_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    _patch_boto3_client(monkeypatch)
    assert isinstance(create_provider(), NvidiaProvider)


def test_create_provider_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    _patch_boto3_client(monkeypatch)
    assert isinstance(create_provider(), OpenAIProvider)


def test_create_provider_from_enum(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_boto3_client(monkeypatch)
    assert isinstance(create_provider(LLMProvider.CLAUDE), ClaudeProvider)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("claude", ClaudeProvider),
        ("nvidia", NvidiaProvider),
        (" OPENAI ", OpenAIProvider),
    ],
)
def test_create_provider_explicit(
    name: str,
    expected: type[BaseProvider],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_boto3_client(monkeypatch)
    assert isinstance(create_provider(name), expected)


def test_create_provider_model_id_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL_ID", "custom.model-id")
    _patch_boto3_client(monkeypatch)
    assert create_provider("claude").model_id == "custom.model-id"
    assert create_provider("nvidia").model_id == "custom.model-id"
    assert create_provider("openai").model_id == "custom.model-id"


def test_create_provider_unsupported() -> None:
    with pytest.raises(UnsupportedProviderError, match="Unsupported provider: 'gpt'"):
        create_provider("gpt")
