"""Environment-based runtime configuration."""

from __future__ import annotations

from functools import lru_cache
import json
import logging

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import Field, ValidationError, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from news_agent.enums import LLMProvider
from news_agent.errors import ConfigError

logger = logging.getLogger(__name__)

DEFAULT_LLM_MODEL_ID = "nvidia.nemotron-nano-9b-v2"
DEFAULT_FETCH_TIMEOUT_SECONDS = 15.0
DEFAULT_FETCH_USER_AGENT = "news-agent/1.0"


class Settings(BaseSettings):
    """Resolved runtime settings for one process or Lambda container."""

    model_config = SettingsConfigDict(extra="ignore", frozen=True, env_file=None)

    llm_provider: LLMProvider = LLMProvider.NVIDIA
    llm_model_id: str = DEFAULT_LLM_MODEL_ID
    langfuse_secret_arn: str = ""
    langfuse_secret_key: str = ""
    langfuse_public_key: str = ""
    langfuse_base_url: str = ""
    fetch_timeout_seconds: float = Field(default=DEFAULT_FETCH_TIMEOUT_SECONDS, gt=0)
    fetch_user_agent: str = DEFAULT_FETCH_USER_AGENT
    summary_system_prompt: str | None = None
    sentiment_system_prompt: str | None = None

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_provider(cls, value: object) -> object:
        if isinstance(value, LLMProvider):
            return value
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
        return LLMProvider.NVIDIA

    @field_validator("llm_model_id", "fetch_user_agent", mode="before")
    @classmethod
    def _blank_to_default_str(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, str) and value.strip():
            return value.strip()
        if info.field_name == "fetch_user_agent":
            return DEFAULT_FETCH_USER_AGENT
        return DEFAULT_LLM_MODEL_ID

    @field_validator("fetch_timeout_seconds", mode="before")
    @classmethod
    def _blank_timeout_to_default(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return DEFAULT_FETCH_TIMEOUT_SECONDS
        return value

    @field_validator(
        "langfuse_secret_arn",
        "langfuse_secret_key",
        "langfuse_public_key",
        "langfuse_base_url",
        mode="before",
    )
    @classmethod
    def _blank_to_empty(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return ""
        return value.strip() if isinstance(value, str) else value

    @field_validator("summary_system_prompt", "sentiment_system_prompt", mode="before")
    @classmethod
    def _blank_prompt_to_none(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value.strip() if isinstance(value, str) else value

    @property
    def langfuse_enabled(self) -> bool:
        """Return True when secret, public key, and base URL are all set."""
        return bool(
            self.langfuse_secret_key and self.langfuse_public_key and self.langfuse_base_url
        )


def _format_config_error(exc: ValidationError) -> str:
    """Turn a Pydantic validation error into a ConfigError message."""
    err = exc.errors()[0]
    loc = str(err["loc"][0]) if err["loc"] else "settings"
    return f"Invalid {loc.upper()}: {err['msg']}"


def _fetch_secret_string(secret_id: str) -> str:
    """Read a Langfuse secret key from AWS Secrets Manager.

    Accepts either a plain string secret or a JSON object with ``secret_key`` /
    ``LANGFUSE_SECRET_KEY``.
    """
    logger.info("fetching langfuse secret from secrets manager secret_id=%s", secret_id)
    client = boto3.client("secretsmanager")
    response = client.get_secret_value(SecretId=secret_id)
    value = response.get("SecretString") or ""
    if not value:
        logger.info("secrets manager returned an empty secret string")
        return ""
    if value[:1] not in "{[":
        logger.info("secrets manager returned a plain-string secret")
        return value
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        logger.info("secrets manager secret was not valid JSON")
        return ""
    if not isinstance(parsed, dict):
        logger.info("secrets manager secret JSON was not an object")
        return ""
    secret = parsed.get("secret_key") or parsed.get("LANGFUSE_SECRET_KEY") or ""
    if not isinstance(secret, str):
        logger.info("secrets manager secret key field was not a string")
        return ""
    logger.info("loaded langfuse secret key from secrets manager JSON")
    return secret


def _load_langfuse_secret_key(secret_arn: str) -> str:
    """Load the Langfuse secret key from Secrets Manager when an ARN is set."""
    try:
        return _fetch_secret_string(secret_arn)
    except (BotoCoreError, ClientError) as exc:
        logger.info("failed to read langfuse secret from secrets manager error=%s", exc)
        return ""


def _load_settings() -> Settings:
    """Build :class:`Settings` from the current process environment."""
    logger.info("loading runtime settings from environment")
    try:
        settings = Settings()
    except ValidationError as exc:
        raise ConfigError(_format_config_error(exc)) from exc

    if settings.langfuse_secret_arn:
        settings = settings.model_copy(
            update={"langfuse_secret_key": _load_langfuse_secret_key(settings.langfuse_secret_arn)}
        )
    else:
        logger.info("LANGFUSE_SECRET_ARN unset; using LANGFUSE_SECRET_KEY env fallback")

    logger.info(
        "settings loaded provider=%s model_id=%s langfuse_enabled=%s "
        "fetch_timeout_seconds=%s fetch_user_agent=%s",
        settings.llm_provider.value,
        settings.llm_model_id,
        settings.langfuse_enabled,
        settings.fetch_timeout_seconds,
        settings.fetch_user_agent,
    )
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings.

    The cache is per process (warm Lambda container). Call
    :func:`get_settings.cache_clear` from tests after changing the environment.
    """
    return _load_settings()
