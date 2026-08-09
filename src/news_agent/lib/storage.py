"""Archive news articles to S3 as individual objects."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from uuid import uuid4

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from news_agent.config import get_settings
from news_agent.errors import StorageError
from news_agent.lib.result import ArticleSource

logger = logging.getLogger(__name__)


def save_news_article(
    *,
    text: str,
    source: ArticleSource,
    html: str | None = None,
    url: str | None = None,
) -> str | None:
    """Upload one news article. URL sources are stored as ``.html``, text as ``.txt``."""
    settings = get_settings()
    if not settings.news_s3_bucket:
        logger.info("NEWS_S3_BUCKET unset; skipping news archive")
        return None

    if source == "url":
        if not html:
            raise StorageError("Cannot archive URL news without HTML content")
        body = html
        suffix = "html"
        content_type = "text/html; charset=utf-8"
    else:
        body = text
        suffix = "txt"
        content_type = "text/plain; charset=utf-8"

    day = datetime.now(timezone.utc).strftime("%Y/%m/%d")
    key = f"{settings.news_s3_prefix}/{day}/{uuid4().hex}.{suffix}"
    logger.info(
        "archiving news bucket=%s key=%s source=%s url=%s",
        settings.news_s3_bucket,
        key,
        source,
        url,
    )
    try:
        boto3.client("s3").put_object(
            Bucket=settings.news_s3_bucket,
            Key=key,
            Body=body.encode("utf-8"),
            ContentType=content_type,
        )
    except (BotoCoreError, ClientError) as exc:
        raise StorageError(f"Failed to archive news to S3: {exc}") from exc
    return f"s3://{settings.news_s3_bucket}/{key}"
