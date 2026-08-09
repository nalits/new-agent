from types import SimpleNamespace

import pytest

from news_agent.enums import LLMProvider, Mode
from news_agent.handler import lambda_handler
from news_agent.lib.result import LLMInput, ProcessResult


def _result() -> ProcessResult:
    return ProcessResult(
        mode=Mode.SUMMARY,
        source="text",
        url=None,
        llm_input=LLMInput(system="Be concise.", user="Some news"),
        output="The summary.",
        input_tokens_used=10,
        output_tokens_used=20,
        total_tokens_used=30,
        model_id="nvidia.nemotron-nano-9b-v2",
        provider=LLMProvider.NVIDIA,
        stop_reason="end_turn",
        latency_ms=50,
    )


def test_lambda_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = _result()
    monkeypatch.setattr("news_agent.handler.process_payload", lambda event: expected)

    result = lambda_handler({"mode": "summary", "text": "Some news"}, None)

    assert result == expected.to_dict()
    assert result["llm_input"] == {"system": "Be concise.", "user": "Some news"}
    assert result["output"] == "The summary."
    assert result["input_tokens_used"] == 10
    assert result["output_tokens_used"] == 20


def test_lambda_handler_logs_request_id(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("news_agent.handler.process_payload", lambda event: _result())
    context = SimpleNamespace(aws_request_id="req-123")

    with caplog.at_level("INFO", logger="news_agent"):
        lambda_handler({"mode": "summary", "text": "Some news"}, context)

    assert "request_id=req-123" in caplog.text
