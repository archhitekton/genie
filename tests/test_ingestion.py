"""Tests for document ingestion pipeline."""
import json
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import pytest

from src.chunker import HeadingAwareChunker
from src.ingestors.parts import PartsIngester
from src.ingestors.pdf import PDFIngester
from src.ingestors.web import WebIngester
from src.ingestors.youtube import YouTubeIngester


@pytest.fixture
def test_car_id():
    return str(uuid4())


def test_heading_aware_chunker():
    """Test heading-aware chunking preserves hierarchy."""
    chunker = HeadingAwareChunker()
    markdown = """# Chapter 1
## Introduction
Introduction text here.

## Methods
Methods text here.

### Subsection
Detailed methods.
"""
    chunks = chunker.chunk(markdown)
    assert len(chunks) > 0
    assert "# Chapter 1" in chunks[0]
    assert "## Introduction" in chunks[0] or "## Methods" in chunks[1]


def test_pdf_ingester(test_car_id):
    """Test PDF ingestion with mock file."""
    with patch("src.ingestors.pdf.PDFConverter") as mock_converter_class:
        mock_converter = MagicMock()
        mock_converter.convert.return_value = "# Test PDF\n## Section\nContent here."
        mock_converter_class.return_value = mock_converter

        with patch("src.ingestors.pdf.EmbeddingService") as mock_embedding_class:
            mock_embedding = MagicMock()
            mock_embedding.embed_documents.return_value = [[0.1] * 1024] * 2
            mock_embedding_class.return_value = mock_embedding

            ingester = PDFIngester(test_car_id, "workshop_manual")
            documents = ingester.ingest("test.pdf")

            assert len(documents) > 0
            assert all(d.car_id == UUID(test_car_id) for d in documents)
            assert all(d.namespace == "workshop_manual" for d in documents)
            assert all(d.embedding for d in documents)


def test_web_ingester(test_car_id):
    """Test web page ingestion with mock response."""
    ingester = WebIngester(test_car_id, "forums")

    with patch("src.ingestors.web.requests.get") as mock_get:
        mock_response = MagicMock()
        mock_response.text = "<h1>Test Page</h1><p>Content here</p>"
        mock_get.return_value = mock_response

        with patch("src.ingestors.web.EmbeddingService") as mock_embedding_class:
            mock_embedding = MagicMock()
            mock_embedding.embed_documents.return_value = [[0.2] * 1024] * 2
            mock_embedding_class.return_value = mock_embedding

            documents = ingester.ingest("https://example.com")

            assert len(documents) > 0
            assert all(d.namespace == "forums" for d in documents)


def test_youtube_ingester(test_car_id):
    """Test YouTube ingestion with mock transcript."""
    ingester = YouTubeIngester(test_car_id, "youtube")

    with patch("src.ingestors.youtube.YouTubeTranscriptApi.fetch") as mock_fetch:
        mock_fetch.return_value = [
            {"text": "First part of transcript"},
            {"text": "Second part of transcript"},
        ]

        with patch("src.ingestors.youtube.EmbeddingService") as mock_embedding_class:
            mock_embedding = MagicMock()
            mock_embedding.embed_documents.return_value = [[0.3] * 1024] * 2
            mock_embedding_class.return_value = mock_embedding

            documents = ingester.ingest("dQw4w9WgXcQ")

            assert len(documents) > 0
            assert all(d.namespace == "youtube" for d in documents)


def test_parts_ingester(test_car_id):
    """Test parts ingestion from JSON."""
    parts_data = [
        {
            "part_number": "TEST-001",
            "description": "Test Part",
            "supplier": "Test Supplier",
            "price_aud": 99.99,
            "url": "https://example.com/part",
        }
    ]

    with patch("builtins.open", create=True) as mock_open:
        mock_open.return_value.__enter__.return_value.read.return_value = json.dumps(
            parts_data
        )

        with patch("src.ingestors.parts.get_client") as mock_client:
            mock_db = MagicMock()
            mock_client.return_value = mock_db

            ingester = PartsIngester(test_car_id)
            ingester.ingest("parts.json")

            assert mock_db.table.called
