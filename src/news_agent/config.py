"""Centralized environment-based configuration.

All runtime settings are read from environment variables so that the same code
behaves correctly locally (CLI) and inside AWS Lambda (``Environment.Variables``).
"""

import os

DEFAULT_LLM_PROVIDER = "nvidia"
DEFAULT_LLM_MODEL_ID = "nvidia.nemotron-nano-9b-v2"


def get_llm_provider() -> str:
    """Return the configured LLM provider (``LLM_PROVIDER``), defaulting to NVIDIA."""
    return os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER)


def get_llm_model_id() -> str:
    """Return the configured Bedrock model ID (``LLM_MODEL_ID``)."""
    return os.getenv("LLM_MODEL_ID", DEFAULT_LLM_MODEL_ID)
