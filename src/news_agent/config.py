"""Environment-based runtime configuration."""

import os

DEFAULT_LLM_PROVIDER = "nvidia"
DEFAULT_LLM_MODEL_ID = "nvidia.nemotron-nano-9b-v2"


def get_llm_provider() -> str:
    """Return ``LLM_PROVIDER``, defaulting to NVIDIA."""
    return os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER)


def get_llm_model_id() -> str:
    """Return ``LLM_MODEL_ID``."""
    return os.getenv("LLM_MODEL_ID", DEFAULT_LLM_MODEL_ID)


def get_langfuse_secret_key() -> str:
    """Return ``LANGFUSE_SECRET_KEY``."""
    return os.getenv("LANGFUSE_SECRET_KEY", "")


def get_langfuse_public_key() -> str:
    """Return ``LANGFUSE_PUBLIC_KEY``."""
    return os.getenv("LANGFUSE_PUBLIC_KEY", "")


def get_langfuse_base_url() -> str:
    """Return ``LANGFUSE_BASE_URL``."""
    return os.getenv("LANGFUSE_BASE_URL", "")
