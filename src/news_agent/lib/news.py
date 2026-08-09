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
    """Extract article body text from HTML, skipping script/style/iframe."""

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
    """Fetch a URL and extract plain-text article content.

    Args:
        url: HTTP(S) URL of the news article.

    Returns:
        Extracted plain text.

    Raises:
        FetchError: If the request fails or no article text can be extracted.
    """
    settings = get_settings()
    logger.info(
        "fetching article url=%s timeout_seconds=%s user_agent=%s",
        url,
        settings.fetch_timeout_seconds,
        settings.fetch_user_agent,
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
    logger.info(
        "extracted article text url=%s chars=%s chunks=%s",
        url,
        len(text),
        len(parser.chunks),
    )
    return text


def require_text(payload: Payload) -> str:
    """Return payload text or raise if it is missing."""
    if payload.text is None:
        raise InvalidPayloadError("Missing required field 'text'")
    return payload.text


def resolve_article(payload: Payload) -> tuple[str, ArticleSource, str | None]:
    """Return article text, its source, and the URL when the article was fetched."""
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
    """Build a :class:`ProcessResult` from an LLM invocation."""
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
        "built process result mode=%s source=%s input_tokens_used=%s output_tokens_used=%s "
        "total_tokens_used=%s model_id=%s provider=%s stop_reason=%s latency_ms=%s",
        result.mode.value,
        result.source,
        result.input_tokens_used,
        result.output_tokens_used,
        result.total_tokens_used,
        result.model_id,
        result.provider.value,
        result.stop_reason,
        result.latency_ms,
    )
    return result


def summarize(
    text: str,
    *,
    source: ArticleSource = "text",
    url: str | None = None,
) -> ProcessResult:
    """Summarize news text with the configured Bedrock provider.

    Args:
        text: Article text to summarize.
        source: Whether ``text`` was supplied inline or fetched from a URL.
        url: Source URL when ``source`` is ``url``.

    Returns:
        Process result whose ``output`` is the summary string.
    """
    logger.info("summarizing article text chars=%s source=%s", len(text), source)
    provider = create_provider()
    system_prompt = get_system_prompt(Mode.SUMMARY)
    call = provider.invoke(system_prompt, text)
    return _to_process_result(
        mode=Mode.SUMMARY,
        source=source,
        url=url,
        system_prompt=system_prompt,
        user_prompt=text,
        call=call,
        output=call.text,
    )


def sentiment(text: str) -> ProcessResult:
    """Return sentiment analysis for ``text``.

    Args:
        text: Article text to analyze.

    Returns:
        Process result whose ``output`` is a :class:`SentimentOutput`.
    """
    logger.info("analyzing sentiment text chars=%s", len(text))
    provider = create_provider()
    system_prompt = get_system_prompt(Mode.SENTIMENT)
    call = provider.invoke(system_prompt, text)
    parsed = parse_sentiment_response(call.text)
    return _to_process_result(
        mode=Mode.SENTIMENT,
        source="text",
        url=None,
        system_prompt=system_prompt,
        user_prompt=text,
        call=call,
        output=parsed,
    )


def _execute_payload(raw: dict[str, object]) -> ProcessResult:
    """Validate and run summary or sentiment without owning the Langfuse span."""
    payload = parse_payload(raw)
    match payload.mode:
        case Mode.SENTIMENT:
            result = sentiment(require_text(payload))
        case Mode.SUMMARY:
            article_text, source, url = resolve_article(payload)
            result = summarize(article_text, source=source, url=url)
        case _ as unreachable:
            raise NotImplementedError(unreachable)
    logger.info("payload processing complete mode=%s", result.mode.value)
    return result


def process_payload(raw: dict[str, object]) -> ProcessResult:
    """Process a payload and return a typed :class:`ProcessResult`.

    When Langfuse is configured, the whole request is a span and each Bedrock
    Converse call is a nested generation exported to ``LANGFUSE_BASE_URL``.

    Args:
        raw: Decoded JSON object from Lambda or the CLI.

    Returns:
        Structured result including ``llm_input``, ``output``, and token usage.
    """
    logger.info("processing news-agent payload")
    try:
        langfuse = get_langfuse_client()
        if langfuse is None:
            logger.info("processing without langfuse parent span")
            return _execute_payload(raw)

        logger.info("processing inside langfuse span name=news-agent")
        with langfuse.start_as_current_observation(as_type="span", name="news-agent") as span:
            span.update(input=raw)
            result = _execute_payload(raw)
            span.update(output=result.to_dict())
            return result
    finally:
        logger.info("flushing langfuse client")
        flush()
