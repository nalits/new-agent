import pytest

from news_agent.handler import lambda_handler


def test_lambda_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = {"mode": "summary", "result": "The summary."}
    monkeypatch.setattr("news_agent.handler.process_payload", lambda event: expected)

    result = lambda_handler({"mode": "summary", "text": "Some news"}, None)

    assert result == expected
