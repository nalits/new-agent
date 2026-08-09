import pytest
from typer.testing import CliRunner

from news_agent.cli import app
from news_agent.enums import LLMProvider, Mode
from news_agent.lib.result import LLMInput, ProcessResult


def test_summary_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "news_agent.cli.process_payload",
        lambda raw: ProcessResult(
            mode=Mode.SUMMARY,
            source="text",
            url=None,
            llm_input=LLMInput(system="sys", user="Some news"),
            output="A concise summary.",
            input_tokens_used=10,
            output_tokens_used=20,
            total_tokens_used=30,
            model_id="nvidia.nemotron-nano-9b-v2",
            provider=LLMProvider.NVIDIA,
            stop_reason="end_turn",
            latency_ms=50,
        ),
    )
    result = CliRunner().invoke(app, ['{"mode": "summary", "text": "Some news"}'])
    assert result.exit_code == 0
    assert '"output": "A concise summary."' in result.output
    assert '"input_tokens_used": 10' in result.output


def test_invalid_json() -> None:
    result = CliRunner().invoke(app, ["not json"])
    assert result.exit_code == 2
    assert "Invalid JSON payload" in result.output


def test_non_object_json() -> None:
    result = CliRunner().invoke(app, ["[1, 2, 3]"])
    assert result.exit_code == 2
    assert "must be a JSON object" in result.output


def test_invalid_mode_exits_with_error() -> None:
    result = CliRunner().invoke(app, ['{"mode": "analyze", "text": "Some news"}'])
    assert result.exit_code == 1
    assert "Invalid mode" in result.output
