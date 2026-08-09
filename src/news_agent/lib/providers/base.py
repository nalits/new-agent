"""Abstract base class for Amazon Bedrock LLM providers."""

from abc import ABC, abstractmethod
from typing import Any

import boto3


class BaseProvider(ABC):
    """Abstract provider for invoking models on Amazon Bedrock.

    Concrete providers implement provider-specific message construction
    (``_build_messages``) and response parsing (``_parse_response``). The
    ``invoke`` method is the shared, provider-agnostic entry point.
    """

    def __init__(self, *, model_id: str, client: Any | None = None) -> None:
        self._model_id = model_id
        self._client = client if client is not None else boto3.client("bedrock-runtime")

    @abstractmethod
    def _build_messages(self, prompt: str) -> list[dict[str, Any]]:
        """Build the provider-specific message payload for a user prompt."""
        raise NotImplementedError

    @abstractmethod
    def _parse_response(self, response: dict[str, Any]) -> str:
        """Parse the provider-specific ``converse`` response into plain text."""
        raise NotImplementedError

    def invoke(self, system_prompt: str, user_prompt: str) -> str:
        """Invoke the model via Bedrock ``converse`` and return parsed text.

        Args:
            system_prompt: The system-level instruction.
            user_prompt: The user prompt (e.g. the news text).

        Returns:
            The parsed assistant text.
        """
        response = self._client.converse(
            modelId=self._model_id,
            system=[{"text": system_prompt}],
            messages=self._build_messages(user_prompt),
        )
        return self._parse_response(response)
