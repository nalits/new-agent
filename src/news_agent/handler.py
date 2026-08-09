"""AWS Lambda entry point for the news-agent."""

from news_agent.lib.news import process_payload


def lambda_handler(event: dict[str, object], context: object) -> dict[str, object]:
    """Delegate a Lambda event to :func:`process_payload`."""
    return process_payload(event)
