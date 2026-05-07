"""Embedding service using Voyage AI."""
import time

import voyageai

from src.config import settings


class EmbeddingService:
    def __init__(self):
        self.client = voyageai.Client(api_key=settings.voyage_api_key)
        self.model = "voyage-3.5-lite"
        self.dimension = settings.voyage_embedding_dimension
        self.batch_size = settings.voyage_batch_size

    def embed_documents(self, texts: list[str], input_type: str = "document") -> list[list[float]]:
        """Embed batch of texts with retry on rate limit."""
        if not texts:
            return []

        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            retries = 0
            max_retries = 3

            while retries < max_retries:
                try:
                    result = self.client.embed(
                        batch,
                        model=self.model,
                        input_type=input_type,
                    )
                    all_embeddings.extend(result.embeddings)
                    break
                except Exception:
                    retries += 1
                    if retries >= max_retries:
                        raise
                    wait_time = 2**retries
                    time.sleep(wait_time)

        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed single query text."""
        result = self.client.embed(
            [text],
            model=self.model,
            input_type="query",
        )
        return result.embeddings[0]
