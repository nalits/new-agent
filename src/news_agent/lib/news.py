"""News processing: fetching, summarization, and sentiment analysis."""

from __future__ import annotations

from html.parser import HTMLParser
import logging

import httpx
from typing_extensions import override

from news_agent.config import get_settings
from news_agent.enums import Mode
from news_agent.errors import FetchError, InvalidPayloadError
from news_agent.lib.observe import flush, get_langfuse_client
from news_agent.lib.payload import Payload, parse_payload
from news_agent.lib.prompts import get_system_prompt
from news_agent.lib.providers.factory import create_provider
from news_agent.lib.providers.parsing import parse_sentiment_response
from news_agent.lib.result import (
    ArticleSource,
    LLMCallResult,
    LLMInput,
    ProcessResult,
    SentimentOutput,
)

logger = logging.getLogger(__name__)

_CONTENT_TAGS = frozenset(
    {"title", "h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "figcaption"}
)
_SKIP_TAGS = frozenset({"script", "style", "noscript", "iframe"})


class _ArticleTextParser(HTMLParser):
    """Extract readable text from common article HTML tags."""

    def __init__(self) -> None:
        super().__init__()
        self._capturing = False
        self._skip_depth = 0
        self._current: list[str] = []
        self.chunks: list[str] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        if tag in _CONTENT_TAGS:
            self._capturing = True

    @override
    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        if tag in _CONTENT_TAGS and self._capturing:
            self._capturing = False
            text = " ".join("".join(self._current).split())
            self._current = []
            if text:
                self.chunks.append(text)

    @override
    def handle_data(self, data: str) -> None:
        if self._capturing and self._skip_depth == 0:
            self._current.append(data)


def fetch_article(url: str) -> str:
    """Fetch a URL and extract plain-text article content."""
    settings = get_settings()
    logger.info(
        "fetching article url=%s timeout_seconds=%s",
        url,
        settings.fetch_timeout_seconds,
    )
    try:
        response = httpx.get(
            url,
            timeout=settings.fetch_timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": settings.fetch_user_agent},
        )
        logger.info("article fetch completed url=%s status_code=%s", url, response.status_code)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.info("article fetch failed url=%s error=%s", url, exc)
        raise FetchError(f"Failed to fetch {url}: {exc}") from exc

    parser = _ArticleTextParser()
    parser.feed(response.text)
    text = "\n".join(parser.chunks).strip()
    if not text:
        logger.info("no article text extracted url=%s", url)
        raise FetchError(f"No article text could be extracted from {url}")
    logger.info("extracted article text url=%s chars=%s", url, len(text))
    return text


def resolve_article(payload: Payload) -> tuple[str, ArticleSource, str | None]:
    """Return article text, source, and URL when fetched."""
    if payload.text is not None:
        logger.info("using inline article text chars=%s", len(payload.text))
        return payload.text, "text", None
    if payload.url is None:
        raise InvalidPayloadError("Mode 'summary' requires either 'text' or 'url'")
    return fetch_article(payload.url), "url", payload.url


def _to_process_result(
    *,
    mode: Mode,
    source: ArticleSource,
    url: str | None,
    system_prompt: str,
    user_prompt: str,
    call: LLMCallResult,
    output: str | SentimentOutput,
) -> ProcessResult:
    settings = get_settings()
    result = ProcessResult(
        mode=mode,
        source=source,
        url=url,
        llm_input=LLMInput(system=system_prompt, user=user_prompt),
        output=output,
        input_tokens_used=call.usage.input_tokens,
        output_tokens_used=call.usage.output_tokens,
        total_tokens_used=call.usage.total_tokens,
        model_id=call.model_id,
        provider=settings.llm_provider,
        stop_reason=call.stop_reason,
        latency_ms=call.latency_ms,
    )
    logger.info(
        "built process result mode=%s source=%s input_tokens=%s output_tokens=%s "
        "model_id=%s provider=%s stop_reason=%s latency_ms=%s",
        result.mode.value,
        result.source,
        result.input_tokens_used,
        result.output_tokens_used,
        result.model_id,
        result.provider.value,
        result.stop_reason,
        result.latency_ms,
    )
    return result


def _run_llm(
    mode: Mode,
    text: str,
    *,
    source: ArticleSource,
    url: str | None,
) -> ProcessResult:
    provider = create_provider()
    system_prompt = get_system_prompt(mode)
    call = provider.invoke(system_prompt, text)
    output: str | SentimentOutput = (
        parse_sentiment_response(call.text) if mode is Mode.SENTIMENT else call.text
    )
    return _to_process_result(
        mode=mode,
        source=source,
        url=url,
        system_prompt=system_prompt,
        user_prompt=text,
        call=call,
        output=output,
    )


def summarize(
    text: str,
    *,
    source: ArticleSource = "text",
    url: str | None = None,
) -> ProcessResult:
    """Summarize news text with the configured provider."""
    logger.info("summarizing article text chars=%s source=%s", len(text), source)
    return _run_llm(Mode.SUMMARY, text, source=source, url=url)


def sentiment(text: str) -> ProcessResult:
    """Return sentiment analysis for ``text``."""
    logger.info("analyzing sentiment text chars=%s", len(text))
    return _run_llm(Mode.SENTIMENT, text, source="text", url=None)


def _execute_payload(raw: dict[str, object]) -> ProcessResult:
    payload = parse_payload(raw)
    match payload.mode:
        case Mode.SENTIMENT:
            assert payload.text is not None
            result = sentiment(payload.text)
        case Mode.SUMMARY:
            article_text, source, url = resolve_article(payload)
            result = summarize(article_text, source=source, url=url)
        case _ as unreachable:
            raise NotImplementedError(unreachable)
    logger.info("payload processing complete mode=%s", result.mode.value)
    return result


def process_payload(raw: dict[str, object]) -> ProcessResult:
    """Validate a request and run summary or sentiment analysis."""
    logger.info("processing news-agent payload")
    try:
        langfuse = get_langfuse_client()
        if langfuse is None:
            return _execute_payload(raw)

        logger.info("processing inside tracing span name=news-agent")
        with langfuse.start_as_current_observation(as_type="span", name="news-agent") as span:
            span.update(input=raw)
            result = _execute_payload(raw)
            span.update(output=result.to_dict())
            return result
    finally:
        flush()
