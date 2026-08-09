from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from news_agent.enums import LLMProvider, Mode, SentimentLabel
from news_agent.errors import FetchError, InvalidPayloadError, LLMResponseError
from news_agent.lib.news import (
    FetchedArticle,
    fetch_article,
    process_payload,
    resolve_article,
    sentiment,
    summarize,
)
from news_agent.lib.payload import Payload
from news_agent.lib.prompts import get_news_classify_prompt, get_system_prompt
from news_agent.lib.result import LLMCallResult, SentimentOutput, TokenUsage

_ARTICLE_HTML = """<html><head><title>Breaking News</title></head><body>
<script>var tracking = "ignore me";</script>
<p>First  paragraph.</p>
<p>   </p>
<h2>Headline</h2>
<div>Not an article element</div>
</body></html>"""

_NEWS_YES = '{"is_news": true, "rationale": "Reports a current event."}'
_NEWS_NO = '{"is_news": false, "rationale": "Not a news article."}'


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
    def __init__(self, *responses: str) -> None:
        self.responses = list(responses)
        self.invoked: list[tuple[str, str]] = []

    def invoke(self, system_prompt: str, user_prompt: str) -> LLMCallResult:
        self.invoked.append((system_prompt, user_prompt))
        text = self.responses.pop(0) if self.responses else ""
        return LLMCallResult(
            text=text,
            usage=TokenUsage(input_tokens=10, output_tokens=20, total_tokens=30),
            model_id="nvidia.nemotron-nano-9b-v2",
            stop_reason="end_turn",
            latency_ms=50,
        )


def _summary_dict(
    user_prompt: str,
    output: str,
    *,
    source: str = "text",
    url: str | None = None,
    is_news: bool = True,
    s3_uri: str | None = None,
    input_tokens_used: int = 20,
    output_tokens_used: int = 40,
    total_tokens_used: int = 60,
    latency_ms: int = 100,
    system: str | None = None,
) -> dict[str, object]:
    return {
        "mode": "summary",
        "source": source,
        "url": url,
        "llm_input": {
            "system": system if system is not None else get_system_prompt(Mode.SUMMARY),
            "user": user_prompt,
        },
        "output": output,
        "input_tokens_used": input_tokens_used,
        "output_tokens_used": output_tokens_used,
        "total_tokens_used": total_tokens_used,
        "model_id": "nvidia.nemotron-nano-9b-v2",
        "provider": LLMProvider.NVIDIA.value,
        "stop_reason": "end_turn",
        "latency_ms": latency_ms,
        "is_news": is_news,
        "s3_uri": s3_uri,
    }


def test_fetch_article_extracts_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "news_agent.lib.news.httpx.get", lambda url, **kwargs: FakeResponse(_ARTICLE_HTML)
    )
    page = fetch_article("https://example.com/news")
    assert page.text == "Breaking News\nFirst paragraph.\nHeadline"
    assert page.html == _ARTICLE_HTML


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
    fake = FakeProvider(_NEWS_YES, "A concise summary.")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    result = summarize("Some article text.")

    assert result.to_dict() == _summary_dict("Some article text.", "A concise summary.")
    assert fake.invoked == [
        (get_news_classify_prompt(), "Some article text."),
        (get_system_prompt(Mode.SUMMARY), "Some article text."),
    ]


def test_summarize_not_news_skips_archive_and_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider(_NEWS_NO)
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)
    save = MagicMock()
    monkeypatch.setattr("news_agent.lib.news.save_news_article", save)

    result = summarize("A recipe for soup.")

    assert result.to_dict() == _summary_dict(
        "A recipe for soup.",
        "Not a news article.",
        is_news=False,
        input_tokens_used=10,
        output_tokens_used=20,
        total_tokens_used=30,
        latency_ms=50,
        system=get_news_classify_prompt(),
    )
    save.assert_not_called()
    assert fake.invoked == [(get_news_classify_prompt(), "A recipe for soup.")]


def test_summarize_archives_text_when_news(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider(_NEWS_YES, "The summary.")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)
    save = MagicMock(return_value="s3://bucket/news/a.txt")
    monkeypatch.setattr("news_agent.lib.news.save_news_article", save)

    result = summarize("Article text.")

    assert result.is_news is True
    assert result.s3_uri == "s3://bucket/news/a.txt"
    save.assert_called_once_with(text="Article text.", source="text", html=None, url=None)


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
    assert result.is_news is None
    assert result.s3_uri is None
    assert fake.invoked == [(get_system_prompt(Mode.SENTIMENT), "Some article text.")]


def test_sentiment_invalid_llm_response(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider("not json")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    with pytest.raises(LLMResponseError, match="not valid JSON"):
        sentiment("Some article text.")


def test_summarize_invalid_classification(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider("not json")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    with pytest.raises(LLMResponseError, match="not valid JSON"):
        summarize("Some article text.")


def test_process_payload_summary_with_text(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider(_NEWS_YES, "The summary.")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    result = process_payload({"mode": "summary", "text": "Article text."})

    assert result.to_dict() == _summary_dict("Article text.", "The summary.")
    assert fake.invoked == [
        (get_news_classify_prompt(), "Article text."),
        (get_system_prompt(Mode.SUMMARY), "Article text."),
    ]


def test_process_payload_summary_with_url(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider(_NEWS_YES, "The summary.")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)
    monkeypatch.setattr(
        "news_agent.lib.news.fetch_article",
        lambda url: FetchedArticle("Fetched article text.", "<html>Fetched</html>"),
    )
    save = MagicMock(return_value="s3://bucket/news/a.html")
    monkeypatch.setattr("news_agent.lib.news.save_news_article", save)

    result = process_payload({"mode": "summary", "url": "https://example.com/news"})

    assert result.to_dict() == _summary_dict(
        "Fetched article text.",
        "The summary.",
        source="url",
        url="https://example.com/news",
        s3_uri="s3://bucket/news/a.html",
    )
    save.assert_called_once_with(
        text="Fetched article text.",
        source="url",
        html="<html>Fetched</html>",
        url="https://example.com/news",
    )
    assert fake.invoked == [
        (get_news_classify_prompt(), "Fetched article text."),
        (get_system_prompt(Mode.SUMMARY), "Fetched article text."),
    ]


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
    fake = FakeProvider(_NEWS_YES, "The summary.")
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


def test_resolve_article_missing_both() -> None:
    with pytest.raises(InvalidPayloadError, match="requires either 'text' or 'url'"):
        resolve_article(Payload.model_construct(mode=Mode.SUMMARY))


def test_system_prompt_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUMMARY_SYSTEM_PROMPT", "Custom summary prompt.")
    monkeypatch.setenv("SENTIMENT_SYSTEM_PROMPT", "Custom sentiment prompt.")
    monkeypatch.setenv("NEWS_CLASSIFY_SYSTEM_PROMPT", "Custom classify prompt.")
    fake = FakeProvider(_NEWS_YES, "The summary.")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    result = summarize("Article text.")

    assert fake.invoked == [
        ("Custom classify prompt.", "Article text."),
        ("Custom summary prompt.", "Article text."),
    ]
    assert result.llm_input.system == "Custom summary prompt."
    assert get_system_prompt(Mode.SENTIMENT) == "Custom sentiment prompt."
    assert get_news_classify_prompt() == "Custom classify prompt."
