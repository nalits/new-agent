from typing import Any

import httpx
import pytest

from news_agent.errors import FetchError, InvalidPayloadError, LLMResponseError
from news_agent.lib.news import (
    SENTIMENT_SYSTEM_PROMPT,
    SUMMARY_SYSTEM_PROMPT,
    fetch_article,
    process_payload,
    sentiment,
    summarize,
)

_ARTICLE_HTML = """<html><head><title>Breaking News</title></head><body>
<script>var tracking = "ignore me";</script>
<p>First  paragraph.</p>
<p>   </p>
<h2>Headline</h2>
<div>Not an article element</div>
</body></html>"""


class FakeResponse:
    """Fake ``httpx.Response`` exposing only ``text`` and ``raise_for_status``."""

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
    """Fake provider recording invocations and returning a canned response."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.invoked: list[tuple[str, str]] = []

    def invoke(self, system_prompt: str, user_prompt: str) -> str:
        self.invoked.append((system_prompt, user_prompt))
        return self.response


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

    assert result == "A concise summary."
    assert fake.invoked == [(SUMMARY_SYSTEM_PROMPT, "Some article text.")]


def test_sentiment(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = '{"sentiment": "positive", "confidence": 0.9, "rationale": "Strong growth"}'
    fake = FakeProvider(raw)
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    result = sentiment("Some article text.")

    assert result == {"sentiment": "positive", "confidence": 0.9, "rationale": "Strong growth"}
    assert fake.invoked == [(SENTIMENT_SYSTEM_PROMPT, "Some article text.")]


def test_sentiment_invalid_llm_response(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider("not json")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    with pytest.raises(LLMResponseError, match="not valid JSON"):
        sentiment("Some article text.")


def test_process_payload_summary_with_text(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider("The summary.")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    result = process_payload({"mode": "summary", "text": "Article text."})

    assert result == {"mode": "summary", "result": "The summary."}
    assert fake.invoked == [(SUMMARY_SYSTEM_PROMPT, "Article text.")]


def test_process_payload_summary_with_url(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider("The summary.")
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)
    monkeypatch.setattr("news_agent.lib.news.fetch_article", lambda url: "Fetched article text.")

    result = process_payload({"mode": "summary", "url": "https://example.com/news"})

    assert result == {"mode": "summary", "result": "The summary."}
    assert fake.invoked == [(SUMMARY_SYSTEM_PROMPT, "Fetched article text.")]


def test_process_payload_sentiment(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeProvider('{"sentiment": "negative", "confidence": 0.8, "rationale": "Losses"}')
    monkeypatch.setattr("news_agent.lib.news.create_provider", lambda: fake)

    result = process_payload({"mode": "sentiment", "text": "Article text."})

    assert result == {
        "mode": "sentiment",
        "result": {"sentiment": "negative", "confidence": 0.8, "rationale": "Losses"},
    }


def test_process_payload_invalid() -> None:
    with pytest.raises(InvalidPayloadError, match="requires either 'text' or 'url'"):
        process_payload({"mode": "summary"})
