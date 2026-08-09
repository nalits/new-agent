"""AWS Lambda entry point."""

from __future__ import annotations

import logging

from news_agent.lib.news import process_payload

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    logging.getLogger("news_agent").setLevel(logging.INFO)


def lambda_handler(event: dict[str, object], context: object) -> dict[str, object]:
    """Handle a Lambda invocation and return a JSON-serializable result."""
    _configure_logging()
    request_id = getattr(context, "aws_request_id", None)
    logger.info("lambda invoked request_id=%s", request_id)
    result = process_payload(event)
    logger.info(
        "lambda completed request_id=%s mode=%s input_tokens=%s output_tokens=%s",
        request_id,
        result.mode.value,
        result.input_tokens_used,
        result.output_tokens_used,
    )
    return result.to_dict()
