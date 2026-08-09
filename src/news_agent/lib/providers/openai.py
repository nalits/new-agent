"""OpenAI provider for Amazon Bedrock."""

from __future__ import annotations

from typing import Any

from typing_extensions import override

from news_agent.lib.providers.base import BaseProvider


class OpenAIProvider(BaseProvider):
    """Bedrock provider for OpenAI models (``us.openai.*``)."""

    @override
    def _build_messages(self, prompt: str) -> list[dict[str, Any]]:
        """Wrap ``prompt`` in the OpenAI Converse message shape."""
        return [{"role": "user", "content": prompt}]
