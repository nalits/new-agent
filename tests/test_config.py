from unittest.mock import MagicMock

from botocore.exceptions import ClientError
import pytest

from news_agent.config import (
    DEFAULT_FETCH_TIMEOUT_SECONDS,
    DEFAULT_FETCH_USER_AGENT,
    DEFAULT_LLM_MODEL_ID,
    DEFAULT_NEWS_S3_PREFIX,
    Settings,
    get_settings,
)
from news_agent.enums import LLMProvider
from news_agent.errors import ConfigError


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL_ID", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    monkeypatch.delenv("FETCH_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("FETCH_USER_AGENT", raising=False)
    monkeypatch.delenv("SUMMARY_SYSTEM_PROMPT", raising=False)
    monkeypatch.delenv("SENTIMENT_SYSTEM_PROMPT", raising=False)
    monkeypatch.delenv("NEWS_CLASSIFY_SYSTEM_PROMPT", raising=False)
    monkeypatch.delenv("NEWS_S3_BUCKET", raising=False)
    monkeypatch.delenv("NEWS_S3_PREFIX", raising=False)

    settings = get_settings()

    assert settings.llm_provider is LLMProvider.NVIDIA
    assert settings.llm_model_id == DEFAULT_LLM_MODEL_ID
    assert settings.langfuse_secret_arn == ""
    assert settings.langfuse_secret_key == ""
    assert settings.langfuse_public_key == ""
    assert settings.langfuse_base_url == ""
    assert settings.fetch_timeout_seconds == DEFAULT_FETCH_TIMEOUT_SECONDS
    assert settings.fetch_user_agent == DEFAULT_FETCH_USER_AGENT
    assert settings.summary_system_prompt is None
    assert settings.sentiment_system_prompt is None
    assert settings.news_classify_system_prompt is None
    assert settings.news_s3_bucket == ""
    assert settings.news_s3_prefix == DEFAULT_NEWS_S3_PREFIX
    assert settings.langfuse_enabled is False


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL_ID", "us.openai.gpt-custom")
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.example.com")
    monkeypatch.setenv("FETCH_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("FETCH_USER_AGENT", "news-agent-test/2.0")
    monkeypatch.setenv("SUMMARY_SYSTEM_PROMPT", "Summarize briefly.")
    monkeypatch.setenv("SENTIMENT_SYSTEM_PROMPT", "Classify sentiment.")
    monkeypatch.setenv("NEWS_CLASSIFY_SYSTEM_PROMPT", "Is this news?")
    monkeypatch.setenv("NEWS_S3_BUCKET", "news-archive")
    monkeypatch.setenv("NEWS_S3_PREFIX", "articles")

    settings = get_settings()

    assert settings.llm_provider is LLMProvider.OPENAI
    assert settings.llm_model_id == "us.openai.gpt-custom"
    assert settings.langfuse_secret_key == "sk-test"
    assert settings.langfuse_public_key == "pk-test"
    assert settings.langfuse_base_url == "https://langfuse.example.com"
    assert settings.fetch_timeout_seconds == 30.0
    assert settings.fetch_user_agent == "news-agent-test/2.0"
    assert settings.summary_system_prompt == "Summarize briefly."
    assert settings.sentiment_system_prompt == "Classify sentiment."
    assert settings.news_classify_system_prompt == "Is this news?"
    assert settings.news_s3_bucket == "news-archive"
    assert settings.news_s3_prefix == "articles"
    assert settings.langfuse_enabled is True


def test_blank_env_uses_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "  ")
    monkeypatch.setenv("LLM_MODEL_ID", "")
    monkeypatch.setenv("FETCH_USER_AGENT", "   ")
    monkeypatch.setenv("FETCH_TIMEOUT_SECONDS", "")
    monkeypatch.setenv("NEWS_S3_PREFIX", "  ")
    settings = get_settings()
    assert settings.llm_provider is LLMProvider.NVIDIA
    assert settings.llm_model_id == DEFAULT_LLM_MODEL_ID
    assert settings.fetch_user_agent == DEFAULT_FETCH_USER_AGENT
    assert settings.fetch_timeout_seconds == DEFAULT_FETCH_TIMEOUT_SECONDS
    assert settings.news_s3_prefix == DEFAULT_NEWS_S3_PREFIX


def test_settings_accepts_provider_enum() -> None:
    settings = Settings(llm_provider=LLMProvider.CLAUDE)
    assert settings.llm_provider is LLMProvider.CLAUDE
    assert settings.llm_model_id == DEFAULT_LLM_MODEL_ID


def test_invalid_provider_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gpt")
    with pytest.raises(ConfigError, match="Invalid LLM_PROVIDER"):
        get_settings()


@pytest.mark.parametrize("raw", ["abc", "0", "-1"])
def test_invalid_fetch_timeout_raises(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("FETCH_TIMEOUT_SECONDS", raw)
    with pytest.raises(ConfigError, match="Invalid FETCH_TIMEOUT_SECONDS"):
        get_settings()


def test_secret_key_from_secrets_manager_plain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_SECRET_ARN", "langfuse")
    fake = MagicMock()
    fake.get_secret_value.return_value = {"SecretString": "sk-from-sm"}
    monkeypatch.setattr("news_agent.config.boto3.client", lambda *args, **kwargs: fake)

    settings = get_settings()

    assert settings.langfuse_secret_key == "sk-from-sm"
    fake.get_secret_value.assert_called_once_with(SecretId="langfuse")


def test_secret_key_from_secrets_manager_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_SECRET_ARN", "langfuse")
    fake = MagicMock()
    fake.get_secret_value.return_value = {"SecretString": '{"secret_key": "sk-json"}'}
    monkeypatch.setattr("news_agent.config.boto3.client", lambda *args, **kwargs: fake)
    assert get_settings().langfuse_secret_key == "sk-json"


def test_secret_key_from_secrets_manager_json_alt_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "LANGFUSE_SECRET_ARN", "arn:aws:secretsmanager:eu-west-2:123:secret:langfuse"
    )
    fake = MagicMock()
    fake.get_secret_value.return_value = {"SecretString": '{"LANGFUSE_SECRET_KEY": "sk-alt"}'}
    monkeypatch.setattr("news_agent.config.boto3.client", lambda *args, **kwargs: fake)
    settings = get_settings()
    assert settings.langfuse_secret_arn.startswith("arn:aws:secretsmanager")
    assert settings.langfuse_secret_key == "sk-alt"


@pytest.mark.parametrize(
    "secret_string",
    ["{not-json", "[1]", '{"secret_key": 1}', ""],
)
def test_secret_key_from_secrets_manager_invalid(
    monkeypatch: pytest.MonkeyPatch, secret_string: str
) -> None:
    monkeypatch.setenv("LANGFUSE_SECRET_ARN", "langfuse")
    fake = MagicMock()
    fake.get_secret_value.return_value = {"SecretString": secret_string}
    monkeypatch.setattr("news_agent.config.boto3.client", lambda *args, **kwargs: fake)
    assert get_settings().langfuse_secret_key == ""


def test_secret_key_from_secrets_manager_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_SECRET_ARN", "langfuse")

    def raise_error(*args: object, **kwargs: object) -> MagicMock:
        raise ClientError({"Error": {"Code": "ResourceNotFoundException"}}, "GetSecretValue")

    monkeypatch.setattr("news_agent.config.boto3.client", raise_error)
    assert get_settings().langfuse_secret_key == ""
