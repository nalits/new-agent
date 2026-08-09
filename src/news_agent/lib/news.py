"""News processing: article fetching, prompting, and payload orchestration."""

from html.parser import HTMLParser

import httpx
from typing_extensions import override

from news_agent.errors import FetchError
from news_agent.lib.payload import Mode, parse_payload
from news_agent.lib.providers.factory import create_provider
from news_agent.lib.providers.parsing import parse_json_response

_TIMEOUT_SECONDS = 15.0
_USER_AGENT = "news-agent/1.0"

SUMMARY_SYSTEM_PROMPT = (
    "You are a professional news editor. Summarize the provided news article concisely in 3-5 "
    "sentences, highlighting the key facts, context, and implications."
)
SENTIMENT_SYSTEM_PROMPT = (
    "You are a financial news sentiment analyst. Analyze the sentiment of the provided news text "
    "and respond with a single JSON object only: "
    '{"sentiment": "positive"|"negative"|"neutral", "confidence": <float between 0 and 1>, '
    '"rationale": "<brief explanation>"}'
)


class _ArticleTextParser(HTMLParser):
    """Extracts the article body text from an HTML document.

    Collects text within heading, paragraph, list, and title elements while
    skipping script, style, and iframe content.
    """

    _CONTENT_TAGS = frozenset(
        {"title", "h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "figcaption"}
    )
    _SKIP_TAGS = frozenset({"script", "style", "noscript", "iframe"})

    def __init__(self) -> None:
        super().__init__()
        self._capturing = False
        self._skip_depth = 0
        self._current: list[str] = []
        self.chunks: list[str] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
        if tag in self._CONTENT_TAGS:
            self._capturing = True

    @override
    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        if tag in self._CONTENT_TAGS and self._capturing:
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
    """Fetch an article from a URL and extract its plain-text content.

    Args:
        url: The article URL.

    Raises:
        FetchError: If the request fails or no article text can be extracted.

    Returns:
        The extracted article text.
    """
    try:
        response = httpx.get(
            url,
            timeout=_TIMEOUT_SECONDS,
            follow_redirects=True,
            headers={"User-Agent": _USER_AGENT},
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise FetchError(f"Failed to fetch {url}: {exc}") from exc

    parser = _ArticleTextParser()
    parser.feed(response.text)
    text = "\n".join(parser.chunks).strip()
    if not text:
        raise FetchError(f"No article text could be extracted from {url}")
    return text


def summarize(text: str) -> str:
    """Summarize a news article using the configured Bedrock provider."""
    provider = create_provider()
    return provider.invoke(SUMMARY_SYSTEM_PROMPT, text)


def sentiment(text: str) -> dict[str, object]:
    """Analyze the sentiment of a news text using the configured Bedrock provider.

    Returns:
        A dict with ``sentiment``, ``confidence``, and ``rationale`` keys.
    """
    provider = create_provider()
    raw = provider.invoke(SENTIMENT_SYSTEM_PROMPT, text)
    return parse_json_response(raw)


def process_payload(raw: dict[str, object]) -> dict[str, object]:
    """Process a raw payload dict into a result.

    This is the Lambda-ready seam: it is a pure ``dict -> dict`` function with
    no I/O beyond the article fetch and the Bedrock invocation, so a Lambda
    handler can wrap it directly.

    Args:
        raw: The decoded JSON payload.

    Raises:
        InvalidPayloadError: If the payload is malformed.
        FetchError: If the article cannot be fetched.
        LLMResponseError: If the LLM response cannot be parsed.

    Returns:
        A serializable dict: ``{"mode": ..., "result": ...}``.
    """
    payload = parse_payload(raw)

    if payload.mode is Mode.SENTIMENT:
        assert payload.text is not None
        result: object = sentiment(payload.text)
    else:
        if payload.text is not None:
            article_text = payload.text
        else:
            assert payload.url is not None
            article_text = fetch_article(payload.url)
        result = summarize(article_text)

    return {"mode": payload.mode.value, "result": result}
