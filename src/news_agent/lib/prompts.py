"""System prompts keyed by processing mode."""

from __future__ import annotations

import logging

from news_agent.config import get_settings
from news_agent.enums import Mode

logger = logging.getLogger(__name__)

_DEFAULT_SUMMARY_SYSTEM_PROMPT = (
    "You are a professional news editor. Summarize the provided news article concisely in 3-5 "
    "sentences, highlighting the key facts, context, and implications."
)
_DEFAULT_SENTIMENT_SYSTEM_PROMPT = (
    "You are a financial news sentiment analyst. Analyze the sentiment of the provided news text "
    "and respond with a single JSON object only: "
    '{"sentiment": "positive"|"negative"|"neutral", "confidence": <float between 0 and 1>, '
    '"rationale": "<brief explanation>"}'
)
_DEFAULT_NEWS_CLASSIFY_SYSTEM_PROMPT = (
    "You are a news desk editor. Decide whether the provided text is a news article "
    "(a report of a current or recent event). Respond with a single JSON object only: "
    '{"is_news": true|false, "rationale": "<brief explanation>"}'
)

_DEFAULTS: dict[Mode, str] = {
    Mode.SUMMARY: _DEFAULT_SUMMARY_SYSTEM_PROMPT,
    Mode.SENTIMENT: _DEFAULT_SENTIMENT_SYSTEM_PROMPT,
}


def get_system_prompt(mode: Mode) -> str:
    """Return the system prompt for ``mode``, honoring environment overrides."""
    settings = get_settings()
    override: str | None
    match mode:
        case Mode.SUMMARY:
            override = settings.summary_system_prompt
        case Mode.SENTIMENT:
            override = settings.sentiment_system_prompt
        case _ as unreachable:
            raise NotImplementedError(unreachable)
    if override is not None:
        logger.info("using environment override for system prompt mode=%s", mode.value)
        return override
    logger.info("using default system prompt mode=%s", mode.value)
    return _DEFAULTS[mode]


def get_news_classify_prompt() -> str:
    """Return the news-classification system prompt, honoring environment overrides."""
    settings = get_settings()
    if settings.news_classify_system_prompt is not None:
        logger.info("using environment override for news classify prompt")
        return settings.news_classify_system_prompt
    logger.info("using default news classify prompt")
    return _DEFAULT_NEWS_CLASSIFY_SYSTEM_PROMPT
