"""Environment-based runtime configuration."""

from __future__ import annotations

from functools import lru_cache
import json
import os

import boto3
from botocore.exceptions import BotoCoreError, ClientError

DEFAULT_LLM_PROVIDER = "nvidia"
DEFAULT_LLM_MODEL_ID = "nvidia.nemotron-nano-9b-v2"


def get_llm_provider() -> str:
    """Return ``LLM_PROVIDER``, defaulting to NVIDIA."""
    return os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER)


def get_llm_model_id() -> str:
    """Return ``LLM_MODEL_ID``."""
    return os.getenv("LLM_MODEL_ID", DEFAULT_LLM_MODEL_ID)


def get_langfuse_secret_arn() -> str:
    """Return ``LANGFUSE_SECRET_ARN`` (name or ARN of the Secrets Manager secret)."""
    return os.getenv("LANGFUSE_SECRET_ARN", "")


@lru_cache(maxsize=1)
def _fetch_secret_string(secret_id: str) -> str:
    client = boto3.client("secretsmanager")
    response = client.get_secret_value(SecretId=secret_id)
    value = response.get("SecretString") or ""
    if value[:1] not in "{[":
        return value
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return ""
    if not isinstance(parsed, dict):
        return ""
    secret = parsed.get("secret_key") or parsed.get("LANGFUSE_SECRET_KEY") or ""
    return secret if isinstance(secret, str) else ""


def get_langfuse_secret_key() -> str:
    """Return the Langfuse secret key from Secrets Manager, or local env fallback."""
    secret_id = get_langfuse_secret_arn().strip()
    if secret_id:
        try:
            return _fetch_secret_string(secret_id)
        except (BotoCoreError, ClientError):
            return ""
    return os.getenv("LANGFUSE_SECRET_KEY", "")


def get_langfuse_public_key() -> str:
    """Return ``LANGFUSE_PUBLIC_KEY``."""
    return os.getenv("LANGFUSE_PUBLIC_KEY", "")


def get_langfuse_base_url() -> str:
    """Return ``LANGFUSE_BASE_URL``."""
    return os.getenv("LANGFUSE_BASE_URL", "")
