import logging

from pydantic import ConfigDict
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = ConfigDict(env_file=".env", case_sensitive=False)

    anthropic_api_key: str
    voyage_api_key: str
    supabase_url: str
    supabase_service_key: str
    youtube_api_key: str
    log_level: str = "INFO"
    genie_default_car_id: str = ""
    voyage_embedding_dimension: int = 1024
    voyage_batch_size: int = 128
    rag_top_k: int = 5


settings = Settings()
logger = logging.getLogger(__name__)
logger.setLevel(settings.log_level)
