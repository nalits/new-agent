"""NVIDIA Nemotron provider for Amazon Bedrock."""

from __future__ import annotations

from typing import Any

from typing_extensions import override

from news_agent.lib.providers.base import BaseProvider


class NvidiaProvider(BaseProvider):
    """Bedrock provider for NVIDIA Nemotron models (``nvidia.*``)."""

    @override
    def _build_messages(self, prompt: str) -> list[dict[str, Any]]:
        """Wrap ``prompt`` in the Nemotron Converse message shape."""
        return [{"role": "user", "content": [{"text": prompt}]}]
