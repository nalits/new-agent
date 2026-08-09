import pytest
from typer.testing import CliRunner

from news_agent.cli import app


def test_summary_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "news_agent.cli.process_payload",
        lambda raw: {"mode": "summary", "result": "A concise summary."},
    )
    result = CliRunner().invoke(app, ['{"mode": "summary", "text": "Some news"}'])
    assert result.exit_code == 0
    assert '"result": "A concise summary."' in result.output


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
