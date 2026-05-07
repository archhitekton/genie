"""PDF document ingester."""
from uuid import UUID

from src.chunker import HeadingAwareChunker
from src.converters import PDFConverter
from src.embeddings import EmbeddingService
from src.models import Document


class PDFIngester:
    """Ingest PDF documents and convert to Documents with embeddings."""

    def __init__(self, car_id: str, namespace: str):
        self.car_id = car_id
        self.namespace = namespace
        self.converter = PDFConverter()
        self.chunker = HeadingAwareChunker()
        self.embedding_service = EmbeddingService()

    def ingest(self, file_path: str) -> list[Document]:
        """Ingest PDF, convert to Markdown, chunk, embed, return Documents."""
        try:
            # Convert PDF to Markdown
            markdown_text = self.converter.convert(file_path)

            # Chunk Markdown
            chunks = self.chunker.chunk(markdown_text)

            # Embed chunks
            embeddings = self.embedding_service.embed_documents(chunks)

            # Create Documents
            documents = []
            for chunk, embedding in zip(chunks, embeddings):
                doc = Document(
                    car_id=UUID(self.car_id),
                    namespace=self.namespace,
                    content=chunk,
                    embedding=embedding,
                    title=f"{self.namespace} - {file_path}",
                    source_url=file_path,
                )
                documents.append(doc)

            return documents
        except Exception as e:
            print(f"Error ingesting PDF {file_path}: {e}")
            return []
