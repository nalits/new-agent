from pydantic import BaseModel, ValidationError
import pytest

from news_agent.enums import Mode
from news_agent.errors import InvalidPayloadError
from news_agent.lib.payload import Payload, _format_payload_error, parse_payload


def test_parse_summary_with_text() -> None:
    payload = parse_payload({"mode": "summary", "text": "Some news"})
    assert payload == Payload(mode=Mode.SUMMARY, text="Some news")


def test_parse_summary_with_url() -> None:
    payload = parse_payload({"mode": "summary", "url": "https://example.com/news"})
    assert payload == Payload(mode=Mode.SUMMARY, url="https://example.com/news")


def test_parse_summary_requires_input() -> None:
    with pytest.raises(InvalidPayloadError, match="requires either 'text' or 'url'"):
        parse_payload({"mode": "summary"})


def test_parse_summary_rejects_both_text_and_url() -> None:
    with pytest.raises(InvalidPayloadError, match="not both"):
        parse_payload({"mode": "summary", "text": "Some news", "url": "https://example.com/news"})


def test_parse_sentiment_with_text() -> None:
    payload = parse_payload({"mode": "sentiment", "text": "Some news"})
    assert payload == Payload(mode=Mode.SENTIMENT, text="Some news")


def test_parse_sentiment_rejects_url() -> None:
    with pytest.raises(InvalidPayloadError, match="accepts text only"):
        parse_payload({"mode": "sentiment", "url": "https://example.com/news"})


def test_parse_sentiment_requires_text() -> None:
    with pytest.raises(InvalidPayloadError, match="requires 'text'"):
        parse_payload({"mode": "sentiment"})


def test_parse_missing_mode() -> None:
    with pytest.raises(InvalidPayloadError, match="Missing required field 'mode'"):
        parse_payload({"text": "Some news"})


def test_parse_invalid_mode() -> None:
    with pytest.raises(InvalidPayloadError, match="Invalid mode: 'analyze'"):
        parse_payload({"mode": "analyze", "text": "Some news"})


@pytest.mark.parametrize(
    "raw",
    [
        {"mode": "summary", "text": 42},
        {"mode": "summary", "text": "   "},
        {"mode": "summary", "url": 42},
        {"mode": "summary", "url": ""},
    ],
)
def test_parse_non_string_fields(raw: dict[str, object]) -> None:
    with pytest.raises(InvalidPayloadError, match="must be a non-empty string"):
        parse_payload(raw)


def test_parse_explicit_null_url() -> None:
    payload = parse_payload({"mode": "summary", "text": "Some news", "url": None})
    assert payload.url is None


def test_format_payload_error_fallback() -> None:
    class Dummy(BaseModel):
        count: int

    with pytest.raises(ValidationError) as exc_info:
        Dummy.model_validate({"count": "x"})
    assert "integer" in _format_payload_error(exc_info.value)
