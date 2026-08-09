import pytest

from news_agent.enums import LLMProvider, Mode, SentimentLabel
from news_agent.errors import LLMResponseError
from news_agent.lib.providers.parsing import parse_sentiment_response
from news_agent.lib.result import LLMInput, ProcessResult, SentimentOutput


def test_process_result_to_dict_with_sentiment_output() -> None:
    result = ProcessResult(
        mode=Mode.SENTIMENT,
        source="text",
        url=None,
        llm_input=LLMInput(system="sys", user="article"),
        output=SentimentOutput(
            sentiment=SentimentLabel.NEGATIVE,
            confidence=0.8,
            rationale="Losses",
        ),
        input_tokens_used=3,
        output_tokens_used=4,
        total_tokens_used=7,
        model_id="model",
        provider=LLMProvider.CLAUDE,
        stop_reason=None,
        latency_ms=None,
    )

    assert result.to_dict() == {
        "mode": "sentiment",
        "source": "text",
        "url": None,
        "llm_input": {"system": "sys", "user": "article"},
        "output": {"sentiment": "negative", "confidence": 0.8, "rationale": "Losses"},
        "input_tokens_used": 3,
        "output_tokens_used": 4,
        "total_tokens_used": 7,
        "model_id": "model",
        "provider": "claude",
        "stop_reason": None,
        "latency_ms": None,
        "is_news": None,
        "s3_uri": None,
    }


def test_sentiment_output_rejects_non_string_rationale() -> None:
    with pytest.raises(LLMResponseError):
        parse_sentiment_response('{"sentiment": "positive", "confidence": 0.5, "rationale": 12}')
