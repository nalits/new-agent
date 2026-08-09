from collections.abc import Iterator

import pytest

from news_agent.config import get_settings
from news_agent.lib.observe import get_langfuse_client


@pytest.fixture(autouse=True)
def clear_settings_cache() -> Iterator[None]:
    get_settings.cache_clear()
    get_langfuse_client.cache_clear()
    yield
    get_settings.cache_clear()
    get_langfuse_client.cache_clear()
