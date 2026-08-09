"""Amazon Bedrock LLM providers."""

from abc import ABC, abstractmethod
from typing import Any

import boto3

from news_agent.lib.observe import log_bedrock_call
from news_agent.lib.providers.parsing import extract_text


class BaseProvider(ABC):
    """Invokes a Bedrock model via the Converse API."""

    def __init__(self, *, model_id: str, client: Any | None = None) -> None:
        self._model_id = model_id
        self._client = client if client is not None else boto3.client("bedrock-runtime")

    @abstractmethod
    def _build_messages(self, prompt: str) -> list[dict[str, Any]]:
        """Return Converse ``messages`` for the user prompt."""

    def invoke(self, system_prompt: str, user_prompt: str) -> str:
        """Call Bedrock Converse and return the assistant text."""
        response = self._client.converse(
            modelId=self._model_id,
            system=[{"text": system_prompt}],
            messages=self._build_messages(user_prompt),
        )
        output = extract_text(response)
        log_bedrock_call(
            model_id=self._model_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            output=output,
        )
        return output
