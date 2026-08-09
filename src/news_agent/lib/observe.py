"""Optional tracing for Bedrock Converse calls."""

from __future__ import annotations

from contextlib import nullcontext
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
    """Return a cached tracing client, or ``None`` when tracing is not configured."""
    settings = get_settings()
    if not settings.langfuse_enabled:
        logger.info("tracing disabled; bedrock calls will not be exported")
        return None

    from langfuse import Langfuse

    logger.info("initializing tracing client base_url=%s", settings.langfuse_base_url)
    return Langfuse(
        secret_key=settings.langfuse_secret_key,
        public_key=settings.langfuse_public_key,
        base_url=settings.langfuse_base_url,
    )


def langfuse_enabled() -> bool:
    """Return True when tracing credentials are fully configured."""
    return get_langfuse_client() is not None


def flush() -> None:
    """Flush pending trace events in short-lived runtimes."""
    client = get_langfuse_client()
    if client is None:
        return
    logger.info("flushing tracing client")
    client.flush()


def _to_call_result(model_id: str, response: dict[str, Any]) -> LLMCallResult:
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
    """Call Bedrock Converse; record a generation when tracing is enabled."""
    converse_kwargs: dict[str, Any] = {
        "modelId": model_id,
        "system": [{"text": system_prompt}],
        "messages": messages,
    }
    logger.info(
        "invoking bedrock converse model_id=%s system_chars=%s user_chars=%s",
        model_id,
        len(system_prompt),
        len(user_prompt),
    )

    langfuse = get_langfuse_client()
    observation = (
        nullcontext()
        if langfuse is None
        else langfuse.start_as_current_observation(
            as_type="generation",
            name="bedrock-converse",
            model=model_id,
            input={"system": system_prompt, "user": user_prompt},
        )
    )

    with observation as generation:
        try:
            response = bedrock_client.converse(**converse_kwargs)
            result = _to_call_result(model_id, response)
        except Exception as exc:
            if generation is not None:
                logger.info("bedrock converse failed error=%s", exc)
                generation.update(level="ERROR", status_message=str(exc))
            raise

        if generation is not None:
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
            "bedrock converse completed model_id=%s input_tokens=%s output_tokens=%s "
            "stop_reason=%s latency_ms=%s",
            model_id,
            result.usage.input_tokens,
            result.usage.output_tokens,
            result.stop_reason,
            result.latency_ms,
        )
        return result
