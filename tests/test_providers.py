from typing import Any

import pytest

from news_agent.errors import LLMResponseError, UnsupportedProviderError
from news_agent.lib.providers.base import BaseProvider
from news_agent.lib.providers.claude import ClaudeProvider
from news_agent.lib.providers.factory import create_provider
from news_agent.lib.providers.nvidia import NvidiaProvider
from news_agent.lib.providers.openai import OpenAIProvider
from news_agent.lib.providers.parsing import extract_text, parse_json_response


class FakeClient:
    """Fake ``bedrock-runtime`` client recording ``converse`` calls."""

    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return self.response


def _text_response(text: str) -> dict[str, Any]:
    return {"output": {"message": {"content": [{"type": "text", "text": text}]}}}


def test_claude_provider_invoke() -> None:
    client = FakeClient(_text_response("The summary."))
    provider = ClaudeProvider(model_id="anthropic.claude-3", client=client)

    result = provider.invoke("Be concise.", "Article text")

    assert result == "The summary."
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

    assert result == "The summary."
    assert client.calls[0]["messages"] == [{"role": "user", "content": "Article text"}]


def test_nvidia_provider_invoke() -> None:
    client = FakeClient(_text_response("The summary."))
    provider = NvidiaProvider(model_id="nvidia.nemotron-nano-9b-v2", client=client)

    result = provider.invoke("Be concise.", "Article text")

    assert result == "The summary."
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
    assert create_provider("claude")._model_id == "custom.model-id"
    assert create_provider("nvidia")._model_id == "custom.model-id"
    assert create_provider("openai")._model_id == "custom.model-id"


def test_create_provider_unsupported() -> None:
    with pytest.raises(UnsupportedProviderError, match="Unsupported provider: 'gpt'"):
        create_provider("gpt")
