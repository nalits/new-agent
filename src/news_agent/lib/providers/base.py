"""Amazon Bedrock LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from typing import Any

import boto3

from news_agent.lib.observe import invoke_bedrock_converse
from news_agent.lib.result import LLMCallResult

logger = logging.getLogger(__name__)


class BaseProvider(ABC):
    """Invokes a Bedrock model via Langfuse-wrapped Converse calls.

    Subclasses only customize how the user prompt is wrapped in ``messages``.
    """

    def __init__(self, *, model_id: str, client: Any | None = None) -> None:
        """Create a provider.

        Args:
            model_id: Bedrock model identifier.
            client: Optional ``bedrock-runtime`` client (injected in tests).
        """
        self._model_id = model_id
        self._client = client if client is not None else boto3.client("bedrock-runtime")
        logger.info("initialized provider class=%s model_id=%s", type(self).__name__, model_id)

    @property
    def model_id(self) -> str:
        """Bedrock model identifier used for Converse calls."""
        return self._model_id

    @abstractmethod
    def _build_messages(self, prompt: str) -> list[dict[str, Any]]:
        """Return Converse ``messages`` for the user prompt."""

    def invoke(self, system_prompt: str, user_prompt: str) -> LLMCallResult:
        """Call Bedrock Converse (traced with Langfuse) and return usage metadata.

        Args:
            system_prompt: System instruction for the model.
            user_prompt: User / article text.

        Returns:
            Structured invocation result including token usage.
        """
        return invoke_bedrock_converse(
            self._client,
            model_id=self._model_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            messages=self._build_messages(user_prompt),
        )
