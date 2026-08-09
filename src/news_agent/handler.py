"""AWS Lambda entry point for the news-agent."""

from news_agent.lib.news import process_payload


def lambda_handler(event: dict[str, object], context: object) -> dict[str, object]:
    """Handle a Lambda invocation by delegating to :func:`process_payload`.

    Args:
        event: The Lambda event dict (the JSON payload).
        context: The Lambda runtime context (unused).

    Returns:
        The serializable result dict.
    """
    return process_payload(event)
