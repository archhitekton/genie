"""Web page ingester."""
from uuid import UUID

import requests

from src.chunker import HeadingAwareChunker
from src.embeddings import EmbeddingService
from src.models import Document


class WebIngester:
    """Ingest web pages and convert to Documents with embeddings."""

    def __init__(self, car_id: str, namespace: str):
        self.car_id = car_id
        self.namespace = namespace
        self.chunker = HeadingAwareChunker()
        self.embedding_service = EmbeddingService()

    def ingest(self, url: str) -> list[Document]:
        """Fetch HTML, convert to Markdown, chunk, embed, return Documents."""
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()

            # Simple HTML to Markdown conversion (basic)
            html = response.text
            markdown_text = self._html_to_markdown(html)

            # Chunk
            chunks = self.chunker.chunk(markdown_text)

            # Embed
            embeddings = self.embedding_service.embed_documents(chunks)

            # Create Documents
            documents = []
            for chunk, embedding in zip(chunks, embeddings):
                doc = Document(
                    car_id=UUID(self.car_id),
                    namespace=self.namespace,
                    content=chunk,
                    embedding=embedding,
                    title=f"{self.namespace} - {url}",
                    source_url=url,
                )
                documents.append(doc)

            return documents
        except Exception as e:
            print(f"Error ingesting web page {url}: {e}")
            return []

    def _html_to_markdown(self, html: str) -> str:
        """Simple HTML to Markdown conversion."""
        import re

        # Remove script and style tags
        html = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL)
        html = re.sub(r"<style[^>]*>.*?</style>", "", html, flags=re.DOTALL)

        # Convert basic tags
        html = re.sub(r"<h1[^>]*>([^<]+)</h1>", r"# \1", html)
        html = re.sub(r"<h2[^>]*>([^<]+)</h2>", r"## \1", html)
        html = re.sub(r"<h3[^>]*>([^<]+)</h3>", r"### \1", html)
        html = re.sub(r"<p[^>]*>([^<]*)</p>", r"\1\n", html)
        html = re.sub(r"<br\s*/?>\s*", "\n", html)
        html = re.sub(r"<[^>]+>", "", html)

        # Remove excess whitespace
        html = re.sub(r"\n\s*\n", "\n", html)

        return html.strip()
