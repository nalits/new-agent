"""CloudWatch logging and optional self-hosted Langfuse tracing."""

from __future__ import annotations

import logging
from typing import Any

from news_agent.config import (
    get_langfuse_base_url,
    get_langfuse_public_key,
    get_langfuse_secret_key,
)

logger = logging.getLogger("news_agent")


def langfuse_enabled() -> bool:
    """Return True when secret, public key, and base URL are all set."""
    return bool(
        get_langfuse_secret_key() and get_langfuse_public_key() and get_langfuse_base_url()
    )


def _langfuse_client() -> Any:
    from langfuse import Langfuse

    return Langfuse(
        secret_key=get_langfuse_secret_key(),
        public_key=get_langfuse_public_key(),
        base_url=get_langfuse_base_url(),
    )


def log_bedrock_call(*, model_id: str, system_prompt: str, user_prompt: str, output: str) -> None:
    """Log prompt, Bedrock invoke, and output; trace to Langfuse when configured."""
    logger.info("bedrock prompt system=%s user=%s", system_prompt, user_prompt)
    logger.info("bedrock invoke model_id=%s", model_id)
    logger.info("bedrock output=%s", output)

    if not langfuse_enabled():
        return

    client = _langfuse_client()
    with client.start_as_current_observation(
        as_type="generation",
        name="bedrock-converse",
        model=model_id,
    ) as generation:
        generation.update(
            input={"system": system_prompt, "user": user_prompt},
            output=output,
        )


def log_result(mode: str, result: object) -> None:
    """Log the summary or sentiment result for CloudWatch."""
    logger.info("result mode=%s output=%s", mode, result)


def flush() -> None:
    """Flush Langfuse in short-lived runtimes such as Lambda."""
    if not langfuse_enabled():
        return
    _langfuse_client().flush()
