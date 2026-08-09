from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from news_agent.enums import LLMProvider, Mode, SentimentLabel
from news_agent.errors import FetchError, InvalidPayloadError, LLMResponseError
from news_agent.lib.news import (
    fetch_article,
    process_payload,
    require_text,
    resolve_article,
    sentiment,
    summarize,
)
from news_agent.lib.payload import Payload
from news_agent.lib.prompts import get_system_prompt
from news_agent.lib.result import LLMCallResult, SentimentOutput, TokenUsage

_ARTICLE_HTML = """<html><head><title>Breaking News</title></head><body>
<script>var tracking = "ignore me";</script>
<p>First  paragraph.</p>
<p>   </p>
<h2>Headline</h2>
<div>Not an article element</div>
</body></html>"""


class FakeResponse:
    def __init__(self, text: str, *, status_code: int = 200) -> None:
        self.text = text
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("GET", "https://example.com/news")
            raise httpx.HTTPStatusError(
                "Server error",
                request=request,
                response=httpx.Response(self.status_code, request=request),
            )


class FakeProvider:
    def __init__(self, response: str) -> None:
        self.response = response
        self.invoked: list[tuple[str, str]] = []

    def invoke(self, system_prompt: str, user_prompt: str) -> LLMCallResult:
        self.invoked.append((system_prompt, user_prompt))
        return LLMCallResult(
            text=self.response,
            usage=TokenUsage(input_tokens=10, output_tokens=20, total_tokens=30),
            model_id="nvidia.nemotron-nano-9b-v2",
            stop_reason="end_turn",
            latency_ms=50,
        )


def _summary_dict(
    user_prompt: str, output: str, *, source: str = "text", url: str | None = None
) -> dict[str, object]:
    return {
        "mode": "summary",
        "source": source,
        "url": url,
        "llm_input": {"system": get_system_prompt(Mode.SUMMARY), "user": user_prompt},
        "output": output,
        "input_tokens_used": 10,
        "output_tokens_used": 20,
        "total_tokens_used": 30,
        "model_id": "nvidia.nemotron-nano-9b-v2",
        "provider": LLMProvider.NVIDIA.value,
        "stop_reason": "end_turn",
        "latency_ms": 50,
    }


def test_fetch_article_extracts_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "news_agent.lib.news.httpx.get", lambda url, **kwargs: FakeResponse(_ARTICLE_HTML)
    )
    text = fetch_article("https://example.com/news")
    assert text == "Breaking News\nFirst paragraph.\nHeadline"


def test_fetch_article_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "news_agent.lib.news.httpx.get", lambda url, **kwargs: FakeResponse("", status_code=404)
    )
    with pytest.raises(FetchError, match="Failed to fetch"):
        fetch_article("https://example.com/news")


def test_fetch_article_network_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_connect_error(url: str, **kwargs: Any) -> FakeResponse:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr("news_agent.lib.news.httpx.get", raise_connect_error)
    with pytest.raises(FetchError, match="Failed to fetch"):
        fetch_article("https://example.com/news")


def test_fetch_article_no_extractable_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "news_agent.lib.news.httpx.get",
        lambda url, **kwargs: FakeResponse("<html><body>plain text</body></html>"),
    )
    with pytest.raises(FetchError, match="No article text"):
        fetch_article("https://example.com/news")


def test_summarize(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider("A concise summary.")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    result = summarize("Some article text.")

    assert result.to_dict() == _summary_dict("Some article text.", "A concise summary.")
    assert fake.invoked == [(get_system_prompt(Mode.SUMMARY), "Some article text.")]


def test_sentiment(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = '{"sentiment": "positive", "confidence": 0.9, "rationale": "Strong growth"}'
    fake = FakeProvider(raw)
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    result = sentiment("Some article text.")

    assert isinstance(result.output, SentimentOutput)
    assert result.output.sentiment is SentimentLabel.POSITIVE
    assert result.to_dict()["output"] == {
        "sentiment": "positive",
        "confidence": 0.9,
        "rationale": "Strong growth",
    }
    assert fake.invoked == [(get_system_prompt(Mode.SENTIMENT), "Some article text.")]


def test_sentiment_invalid_llm_response(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider("not json")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    with pytest.raises(LLMResponseError, match="not valid JSON"):
        sentiment("Some article text.")


def test_process_payload_summary_with_text(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider("The summary.")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    result = process_payload({"mode": "summary", "text": "Article text."})

    assert result.to_dict() == _summary_dict("Article text.", "The summary.")
    assert fake.invoked == [(get_system_prompt(Mode.SUMMARY), "Article text.")]


def test_process_payload_summary_with_url(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider("The summary.")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)
    monkeypatch.setattr("news_agent.lib.news.fetch_article", lambda url: "Fetched article text.")

    result = process_payload({"mode": "summary", "url": "https://example.com/news"})

    assert result.to_dict() == _summary_dict(
        "Fetched article text.",
        "The summary.",
        source="url",
        url="https://example.com/news",
    )
    assert fake.invoked == [(get_system_prompt(Mode.SUMMARY), "Fetched article text.")]


def test_process_payload_sentiment(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider('{"sentiment": "negative", "confidence": 0.8, "rationale": "Losses"}')
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    result = process_payload({"mode": "sentiment", "text": "Article text."})

    assert result.to_dict()["mode"] == "sentiment"
    assert result.to_dict()["output"] == {
        "sentiment": "negative",
        "confidence": 0.8,
        "rationale": "Losses",
    }
    assert result.input_tokens_used == 10
    assert result.output_tokens_used == 20


def test_process_payload_records_langfuse_span(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider("The summary.")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)
    span = MagicMock()
    span.__enter__.return_value = span
    span.__exit__.return_value = None
    client = MagicMock()
    client.start_as_current_observation.return_value = span
    monkeypatch.setattr("news_agent.lib.news.get_langfuse_client", lambda: client)
    monkeypatch.setattr("news_agent.lib.observe.get_langfuse_client", lambda: client)

    result = process_payload({"mode": "summary", "text": "Article text."})

    assert result.output == "The summary."
    client.start_as_current_observation.assert_called_once_with(as_type="span", name="news-agent")
    assert span.update.call_count == 2
    client.flush.assert_called_once()


def test_process_payload_invalid() -> None:
    with pytest.raises(InvalidPayloadError, match="requires either 'text' or 'url'"):
        process_payload({"mode": "summary"})


def test_require_text_missing() -> None:
    with pytest.raises(InvalidPayloadError, match="Missing required field 'text'"):
        require_text(Payload.model_construct(mode=Mode.SENTIMENT))


def test_resolve_article_missing_both() -> None:
    with pytest.raises(InvalidPayloadError, match="requires either 'text' or 'url'"):
        resolve_article(Payload.model_construct(mode=Mode.SUMMARY))


def test_system_prompt_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUMMARY_SYSTEM_PROMPT", "Custom summary prompt.")
    monkeypatch.setenv("SENTIMENT_SYSTEM_PROMPT", "Custom sentiment prompt.")
    fake = FakeProvider("The summary.")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    result = summarize("Article text.")

    assert fake.invoked == [("Custom summary prompt.", "Article text.")]
    assert result.llm_input.system == "Custom summary prompt."
    assert get_system_prompt(Mode.SENTIMENT) == "Custom sentiment prompt."
