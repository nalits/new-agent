from unittest.mock import MagicMock

from botocore.exceptions import ClientError
import pytest

from news_agent.errors import StorageError
from news_agent.lib.storage import save_news_article


def test_save_skipped_without_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEWS_S3_BUCKET", raising=False)
    assert save_news_article(text="hello", source="text") is None


def test_save_text_as_txt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEWS_S3_BUCKET", "archive-bucket")
    monkeypatch.setenv("NEWS_S3_PREFIX", "stories")
    fake = MagicMock()
    monkeypatch.setattr("news_agent.lib.storage.boto3.client", lambda *args, **kwargs: fake)

    uri = save_news_article(text="Article body", source="text")

    assert uri is not None
    assert uri.startswith("s3://archive-bucket/stories/")
    assert uri.endswith(".txt")
    kwargs = fake.put_object.call_args.kwargs
    assert kwargs["Bucket"] == "archive-bucket"
    assert kwargs["Key"].startswith("stories/")
    assert kwargs["Key"].endswith(".txt")
    assert kwargs["Body"] == b"Article body"
    assert kwargs["ContentType"] == "text/plain; charset=utf-8"


def test_save_url_as_html(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEWS_S3_BUCKET", "archive-bucket")
    monkeypatch.delenv("NEWS_S3_PREFIX", raising=False)
    fake = MagicMock()
    monkeypatch.setattr("news_agent.lib.storage.boto3.client", lambda *args, **kwargs: fake)

    uri = save_news_article(
        text="Extracted",
        source="url",
        html="<html>page</html>",
        url="https://example.com/news",
    )

    assert uri is not None
    assert uri.startswith("s3://archive-bucket/news/")
    assert uri.endswith(".html")
    kwargs = fake.put_object.call_args.kwargs
    assert kwargs["Key"].endswith(".html")
    assert kwargs["Body"] == b"<html>page</html>"
    assert kwargs["ContentType"] == "text/html; charset=utf-8"


def test_save_url_without_html_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEWS_S3_BUCKET", "archive-bucket")
    with pytest.raises(StorageError, match="without HTML"):
        save_news_article(text="Extracted", source="url", html=None)


def test_save_s3_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEWS_S3_BUCKET", "archive-bucket")

    def raise_error(*args: object, **kwargs: object) -> MagicMock:
        raise ClientError({"Error": {"Code": "AccessDenied"}}, "PutObject")

    monkeypatch.setattr("news_agent.lib.storage.boto3.client", raise_error)
    with pytest.raises(StorageError, match="Failed to archive"):
        save_news_article(text="Article body", source="text")
