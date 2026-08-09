"""News processing: fetching, summarization, and sentiment analysis."""

from __future__ import annotations

from html.parser import HTMLParser
import logging
from typing import NamedTuple

import httpx
from typing_extensions import override

from news_agent.config import get_settings
from news_agent.enums import Mode
from news_agent.errors import FetchError, InvalidPayloadError
from news_agent.lib.observe import flush, get_langfuse_client
from news_agent.lib.payload import Payload, parse_payload
from news_agent.lib.prompts import get_news_classify_prompt, get_system_prompt
from news_agent.lib.providers.factory import create_provider
from news_agent.lib.providers.parsing import parse_news_classification, parse_sentiment_response
from news_agent.lib.result import (
    ArticleSource,
    LLMCallResult,
    LLMInput,
    NewsClassification,
    ProcessResult,
    SentimentOutput,
    TokenUsage,
)
from news_agent.lib.storage import save_news_article

logger = logging.getLogger(__name__)

_CONTENT_TAGS = frozenset(
    {"title", "h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "figcaption"}
)
_SKIP_TAGS = frozenset({"script", "style", "noscript", "iframe"})


class FetchedArticle(NamedTuple):
    text: str
    html: str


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


def fetch_article(url: str) -> FetchedArticle:
    """Fetch a URL and extract plain-text article content plus raw HTML."""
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

    html = response.text
    parser = _ArticleTextParser()
    parser.feed(html)
    text = "\n".join(parser.chunks).strip()
    if not text:
        logger.info("no article text extracted url=%s", url)
        raise FetchError(f"No article text could be extracted from {url}")
    logger.info("extracted article text url=%s chars=%s", url, len(text))
    return FetchedArticle(text=text, html=html)


def resolve_article(
    payload: Payload,
) -> tuple[str, ArticleSource, str | None, str | None]:
    """Return article text, source, URL, and raw HTML when fetched."""
    if payload.text is not None:
        logger.info("using inline article text chars=%s", len(payload.text))
        return payload.text, "text", None, None
    if payload.url is None:
        raise InvalidPayloadError("Mode 'summary' requires either 'text' or 'url'")
    fetched = fetch_article(payload.url)
    return fetched.text, "url", payload.url, fetched.html


def _add_optional(left: int | None, right: int | None) -> int | None:
    if right is None:
        return left
    return (left or 0) + right


def _to_process_result(
    *,
    mode: Mode,
    source: ArticleSource,
    url: str | None,
    system_prompt: str,
    user_prompt: str,
    call: LLMCallResult,
    output: str | SentimentOutput,
    extra_usage: TokenUsage | None = None,
    extra_latency_ms: int | None = None,
    is_news: bool | None = None,
    s3_uri: str | None = None,
) -> ProcessResult:
    settings = get_settings()
    input_tokens = call.usage.input_tokens + (extra_usage.input_tokens if extra_usage else 0)
    output_tokens = call.usage.output_tokens + (extra_usage.output_tokens if extra_usage else 0)
    total_tokens = call.usage.total_tokens + (extra_usage.total_tokens if extra_usage else 0)
    result = ProcessResult(
        mode=mode,
        source=source,
        url=url,
        llm_input=LLMInput(system=system_prompt, user=user_prompt),
        output=output,
        input_tokens_used=input_tokens,
        output_tokens_used=output_tokens,
        total_tokens_used=total_tokens,
        model_id=call.model_id,
        provider=settings.llm_provider,
        stop_reason=call.stop_reason,
        latency_ms=_add_optional(call.latency_ms, extra_latency_ms),
        is_news=is_news,
        s3_uri=s3_uri,
    )
    logger.info(
        "built process result mode=%s source=%s is_news=%s s3_uri=%s "
        "input_tokens=%s output_tokens=%s model_id=%s provider=%s",
        result.mode.value,
        result.source,
        result.is_news,
        result.s3_uri,
        result.input_tokens_used,
        result.output_tokens_used,
        result.model_id,
        result.provider.value,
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


def classify_news(text: str) -> tuple[NewsClassification, LLMCallResult]:
    """Decide whether ``text`` is a news article."""
    logger.info("classifying whether text is news chars=%s", len(text))
    provider = create_provider()
    system_prompt = get_news_classify_prompt()
    call = provider.invoke(system_prompt, text)
    parsed = parse_news_classification(call.text)
    logger.info("news classification is_news=%s", parsed.is_news)
    return parsed, call


def summarize(
    text: str,
    *,
    source: ArticleSource = "text",
    url: str | None = None,
    html: str | None = None,
) -> ProcessResult:
    """Classify news, archive it when it is news, then summarize."""
    logger.info("summarizing article text chars=%s source=%s", len(text), source)
    classification, classify_call = classify_news(text)
    if not classification.is_news:
        return _to_process_result(
            mode=Mode.SUMMARY,
            source=source,
            url=url,
            system_prompt=get_news_classify_prompt(),
            user_prompt=text,
            call=classify_call,
            output=classification.rationale,
            is_news=False,
        )

    s3_uri = save_news_article(text=text, source=source, html=html, url=url)
    provider = create_provider()
    system_prompt = get_system_prompt(Mode.SUMMARY)
    summary_call = provider.invoke(system_prompt, text)
    return _to_process_result(
        mode=Mode.SUMMARY,
        source=source,
        url=url,
        system_prompt=system_prompt,
        user_prompt=text,
        call=summary_call,
        output=summary_call.text,
        extra_usage=classify_call.usage,
        extra_latency_ms=classify_call.latency_ms,
        is_news=True,
        s3_uri=s3_uri,
    )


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
            article_text, source, url, html = resolve_article(payload)
            result = summarize(article_text, source=source, url=url, html=html)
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
