"""OpenAI provider for Amazon Bedrock."""

from typing import Any

from typing_extensions import override

from news_agent.lib.providers.base import BaseProvider
from news_agent.lib.providers.parsing import extract_text


class OpenAIProvider(BaseProvider):
    """Bedrock provider for OpenAI models (e.g. ``us.openai.*``)."""

    @override
    def _build_messages(self, prompt: str) -> list[dict[str, Any]]:
        return [{"role": "user", "content": prompt}]

    @override
    def _parse_response(self, response: dict[str, Any]) -> str:
        return extract_text(response)
