import os

import pytest

from src.config import settings
from src.db import get_client


def test_settings_load_from_env():
    assert settings.anthropic_api_key
    assert settings.voyage_api_key
    assert settings.supabase_url
    assert settings.supabase_service_key
    assert settings.youtube_api_key


def test_settings_defaults():
    assert settings.log_level == "INFO"
    assert settings.voyage_embedding_dimension == 1024
    assert settings.voyage_batch_size == 128
    assert settings.rag_top_k == 5


def test_get_client():
    client = get_client()
    assert client is not None
    client2 = get_client()
    assert client is client2
