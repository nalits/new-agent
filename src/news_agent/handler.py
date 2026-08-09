"""AWS Lambda entry point for the news-agent."""

from __future__ import annotations

import logging

from news_agent.lib.news import process_payload

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    """Ensure news-agent logs are emitted at INFO in the Lambda runtime."""
    logging.getLogger("news_agent").setLevel(logging.INFO)


def lambda_handler(event: dict[str, object], context: object) -> dict[str, object]:
    """Handle a Lambda invocation.

    Args:
        event: JSON payload with ``mode`` and either ``text`` or ``url``.
        context: AWS Lambda context. ``aws_request_id`` is logged when present.

    Returns:
        JSON-serializable dict with ``llm_input``, ``output``, token usage, and
        model metadata. See :meth:`news_agent.lib.result.ProcessResult.to_dict`.
    """
    _configure_logging()
    request_id = getattr(context, "aws_request_id", None)
    logger.info("lambda invoked request_id=%s", request_id)
    result = process_payload(event)
    payload = result.to_dict()
    logger.info(
        "lambda completed request_id=%s mode=%s input_tokens_used=%s output_tokens_used=%s",
        request_id,
        result.mode.value,
        result.input_tokens_used,
        result.output_tokens_used,
    )
    return payload
