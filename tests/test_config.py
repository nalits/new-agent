from unittest.mock import MagicMock

from botocore.exceptions import ClientError
import pytest

from news_agent.config import (
    DEFAULT_LLM_MODEL_ID,
    DEFAULT_LLM_PROVIDER,
    _fetch_secret_string,
    get_langfuse_base_url,
    get_langfuse_public_key,
    get_langfuse_secret_arn,
    get_langfuse_secret_key,
    get_llm_model_id,
    get_llm_provider,
)


@pytest.fixture(autouse=True)
def clear_secret_cache() -> None:
    _fetch_secret_string.cache_clear()


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL_ID", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    assert get_llm_provider() == DEFAULT_LLM_PROVIDER
    assert get_llm_model_id() == DEFAULT_LLM_MODEL_ID
    assert get_langfuse_secret_arn() == ""
    assert get_langfuse_secret_key() == ""
    assert get_langfuse_public_key() == ""
    assert get_langfuse_base_url() == ""


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL_ID", "us.openai.gpt-custom")
    monkeypatch.delenv("LANGFUSE_SECRET_ARN", raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.example.com")
    assert get_llm_provider() == "openai"
    assert get_llm_model_id() == "us.openai.gpt-custom"
    assert get_langfuse_secret_key() == "sk-test"
    assert get_langfuse_public_key() == "pk-test"
    assert get_langfuse_base_url() == "https://langfuse.example.com"


def test_secret_key_from_secrets_manager_plain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_SECRET_ARN", "news-agent/langfuse")
    fake = MagicMock()
    fake.get_secret_value.return_value = {"SecretString": "sk-from-sm"}
    monkeypatch.setattr("news_agent.config.boto3.client", lambda *args, **kwargs: fake)
    assert get_langfuse_secret_key() == "sk-from-sm"
    fake.get_secret_value.assert_called_once_with(SecretId="news-agent/langfuse")


def test_secret_key_from_secrets_manager_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_SECRET_ARN", "news-agent/langfuse")
    fake = MagicMock()
    fake.get_secret_value.return_value = {"SecretString": '{"secret_key": "sk-json"}'}
    monkeypatch.setattr("news_agent.config.boto3.client", lambda *args, **kwargs: fake)
    assert get_langfuse_secret_key() == "sk-json"


def test_secret_key_from_secrets_manager_json_alt_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "LANGFUSE_SECRET_ARN", "arn:aws:secretsmanager:eu-west-2:123:secret:news-agent/langfuse"
    )
    fake = MagicMock()
    fake.get_secret_value.return_value = {"SecretString": '{"LANGFUSE_SECRET_KEY": "sk-alt"}'}
    monkeypatch.setattr("news_agent.config.boto3.client", lambda *args, **kwargs: fake)
    assert get_langfuse_secret_arn().startswith("arn:aws:secretsmanager")
    assert get_langfuse_secret_key() == "sk-alt"


@pytest.mark.parametrize(
    "secret_string",
    ["{not-json", "[1]", '{"secret_key": 1}', ""],
)
def test_secret_key_from_secrets_manager_invalid(
    monkeypatch: pytest.MonkeyPatch, secret_string: str
) -> None:
    monkeypatch.setenv("LANGFUSE_SECRET_ARN", "news-agent/langfuse")
    fake = MagicMock()
    fake.get_secret_value.return_value = {"SecretString": secret_string}
    monkeypatch.setattr("news_agent.config.boto3.client", lambda *args, **kwargs: fake)
    assert get_langfuse_secret_key() == ""


def test_secret_key_from_secrets_manager_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_SECRET_ARN", "news-agent/langfuse")

    def raise_error(*args: object, **kwargs: object) -> MagicMock:
        raise ClientError({"Error": {"Code": "ResourceNotFoundException"}}, "GetSecretValue")

    monkeypatch.setattr("news_agent.config.boto3.client", raise_error)
    assert get_langfuse_secret_key() == ""
