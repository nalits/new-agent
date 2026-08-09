"""Anthropic Claude provider for Amazon Bedrock."""

from __future__ import annotations

from typing import Any

from typing_extensions import override

from news_agent.lib.providers.base import BaseProvider


class ClaudeProvider(BaseProvider):
    """Bedrock provider for Anthropic Claude models (``anthropic.*``)."""

    @override
    def _build_messages(self, prompt: str) -> list[dict[str, Any]]:
        """Wrap ``prompt`` in the Claude Converse message shape."""
        return [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
