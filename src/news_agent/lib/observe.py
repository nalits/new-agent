"""Langfuse tracing for Bedrock Converse calls (self-hosted or cloud)."""

from __future__ import annotations

from functools import lru_cache
import logging
from typing import Any

from news_agent.config import get_settings
from news_agent.lib.providers.parsing import (
    extract_latency_ms,
    extract_stop_reason,
    extract_text,
    extract_usage,
)
from news_agent.lib.result import LLMCallResult

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_langfuse_client() -> Any | None:
    """Return a singleton Langfuse client, or ``None`` when tracing is not configured.

    Credentials come from :func:`news_agent.config.get_settings` (Secrets Manager
    plus ``LANGFUSE_PUBLIC_KEY`` / ``LANGFUSE_BASE_URL``). The same client must be
    used for spans, generations, and :func:`flush` so Lambda exports complete traces.
    """
    settings = get_settings()
    if not settings.langfuse_enabled:
        logger.info("langfuse disabled; bedrock calls will not be traced")
        return None

    from langfuse import Langfuse

    logger.info("initializing langfuse client base_url=%s", settings.langfuse_base_url)
    return Langfuse(
        secret_key=settings.langfuse_secret_key,
        public_key=settings.langfuse_public_key,
        base_url=settings.langfuse_base_url,
    )


def langfuse_enabled() -> bool:
    """Return True when a Langfuse client can be created."""
    enabled = get_langfuse_client() is not None
    logger.info("langfuse enabled=%s", enabled)
    return enabled


def flush() -> None:
    """Flush the Langfuse client in short-lived runtimes such as Lambda."""
    client = get_langfuse_client()
    if client is None:
        logger.info("skipping langfuse flush; tracing is not configured")
        return
    logger.info("flushing langfuse client")
    client.flush()


def _to_call_result(model_id: str, response: dict[str, Any]) -> LLMCallResult:
    """Parse a Bedrock Converse response into :class:`LLMCallResult`."""
    usage = extract_usage(response)
    return LLMCallResult(
        text=extract_text(response),
        usage=usage,
        model_id=model_id,
        stop_reason=extract_stop_reason(response),
        latency_ms=extract_latency_ms(response),
    )


def invoke_bedrock_converse(
    bedrock_client: Any,
    *,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    messages: list[dict[str, Any]],
) -> LLMCallResult:
    """Invoke Bedrock Converse inside a Langfuse generation when tracing is on.

    This is the Langfuse-recommended Bedrock wrap: the model call runs in a
    ``generation`` observation so input, output, and token usage are exported to
    ``LANGFUSE_BASE_URL`` (e.g. ``https://fuse.nalits.com``).

    Args:
        bedrock_client: ``bedrock-runtime`` client (or test double).
        model_id: Bedrock model identifier.
        system_prompt: System prompt sent to the model.
        user_prompt: User / article text (recorded as Langfuse input).
        messages: Converse ``messages`` payload.

    Returns:
        Parsed invocation result including token usage.
    """
    converse_kwargs: dict[str, Any] = {
        "modelId": model_id,
        "system": [{"text": system_prompt}],
        "messages": messages,
    }
    llm_input = {"system": system_prompt, "user": user_prompt}
    logger.info(
        "invoking bedrock converse model_id=%s system_chars=%s user_chars=%s",
        model_id,
        len(system_prompt),
        len(user_prompt),
    )
    logger.info("bedrock prompt system=%s user=%s", system_prompt, user_prompt)

    langfuse = get_langfuse_client()
    if langfuse is None:
        logger.info("calling bedrock converse without langfuse observation")
        response = bedrock_client.converse(**converse_kwargs)
        result = _to_call_result(model_id, response)
        logger.info(
            "bedrock converse completed model_id=%s input_tokens=%s output_tokens=%s "
            "stop_reason=%s latency_ms=%s",
            model_id,
            result.usage.input_tokens,
            result.usage.output_tokens,
            result.stop_reason,
            result.latency_ms,
        )
        logger.info("bedrock output=%s", result.text)
        return result

    logger.info("calling bedrock converse via langfuse generation base_url from settings")
    with langfuse.start_as_current_observation(
        as_type="generation",
        name="bedrock-converse",
        model=model_id,
        input=llm_input,
    ) as generation:
        try:
            response = bedrock_client.converse(**converse_kwargs)
            result = _to_call_result(model_id, response)
        except Exception as exc:
            logger.info("bedrock converse failed error=%s", exc)
            generation.update(level="ERROR", status_message=str(exc))
            raise

        generation.update(
            output=result.text,
            usage_details={
                "input": result.usage.input_tokens,
                "output": result.usage.output_tokens,
                "total": result.usage.total_tokens,
            },
            metadata={
                "stop_reason": result.stop_reason,
                "latency_ms": result.latency_ms,
            },
        )
        logger.info(
            "langfuse generation recorded model_id=%s input_tokens=%s output_tokens=%s "
            "stop_reason=%s latency_ms=%s",
            model_id,
            result.usage.input_tokens,
            result.usage.output_tokens,
            result.stop_reason,
            result.latency_ms,
        )
        logger.info("bedrock output=%s", result.text)
        return result
