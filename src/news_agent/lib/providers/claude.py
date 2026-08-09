"""Anthropic Claude provider for Amazon Bedrock."""

from typing import Any

from typing_extensions import override

from news_agent.lib.providers.base import BaseProvider
from news_agent.lib.providers.parsing import extract_text


class ClaudeProvider(BaseProvider):
    """Bedrock provider for Anthropic Claude models (e.g. ``anthropic.*``)."""

    @override
    def _build_messages(self, prompt: str) -> list[dict[str, Any]]:
        return [{"role": "user", "content": [{"type": "text", "text": prompt}]}]

    @override
    def _parse_response(self, response: dict[str, Any]) -> str:
        return extract_text(response)
