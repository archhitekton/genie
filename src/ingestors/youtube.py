"""YouTube video ingester."""
from uuid import UUID

from youtube_transcript_api import YouTubeTranscriptApi

from src.chunker import HeadingAwareChunker
from src.config import settings
from src.embeddings import EmbeddingService
from src.models import Document


class YouTubeIngester:
    """Ingest YouTube transcripts and convert to Documents with embeddings."""

    def __init__(self, car_id: str, namespace: str):
        self.car_id = car_id
        self.namespace = namespace
        self.chunker = HeadingAwareChunker()
        self.embedding_service = EmbeddingService()
        self.youtube_api_key = settings.youtube_api_key

    def ingest(self, video_id: str) -> list[Document]:
        """Fetch transcript, format as Markdown with speakers, chunk, embed, return Documents."""
        try:
            # Fetch transcript
            transcript = YouTubeTranscriptApi.fetch(video_id)

            # Format as Markdown with speaker context
            markdown_text = self._format_transcript(transcript)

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
                    title=f"{self.namespace} - YouTube {video_id}",
                    source_url=f"https://youtube.com/watch?v={video_id}",
                )
                documents.append(doc)

            return documents
        except Exception as e:
            print(f"Error ingesting YouTube video {video_id}: {e}")
            return []

    def _format_transcript(self, transcript: list[dict]) -> str:
        """Format YouTube transcript as Markdown."""
        markdown_lines = []
        current_speaker = "Speaker"

        for entry in transcript:
            text = entry.get("text", "").strip()
            if text:
                markdown_lines.append(f"## {current_speaker}\n{text}")

        return "\n\n".join(markdown_lines)
