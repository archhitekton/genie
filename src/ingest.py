"""CLI for document ingestion."""
import argparse

from src.ingestors.parts import PartsIngester
from src.ingestors.pdf import PDFIngester
from src.ingestors.web import WebIngester
from src.ingestors.youtube import YouTubeIngester
from src.vector_store import VectorStore


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into GENIE")
    parser.add_argument("--car-id", required=True, help="Car profile UUID")
    parser.add_argument("--source", required=True, choices=["pdf", "web", "youtube", "parts"],
                        help="Document source type")
    parser.add_argument("--path", required=True, help="File path or URL")
    parser.add_argument("--namespace", default="workshop_manual",
                        help="Namespace for document (pdf/web/youtube)")

    args = parser.parse_args()

    vector_store = VectorStore()

    if args.source == "pdf":
        ingester = PDFIngester(args.car_id, args.namespace)
        documents = ingester.ingest(args.path)
        if documents:
            vector_store.upsert(documents)
            print(f"Ingested {len(documents)} documents from PDF")

    elif args.source == "web":
        ingester = WebIngester(args.car_id, args.namespace)
        documents = ingester.ingest(args.path)
        if documents:
            vector_store.upsert(documents)
            print(f"Ingested {len(documents)} documents from web")

    elif args.source == "youtube":
        ingester = YouTubeIngester(args.car_id, args.namespace)
        documents = ingester.ingest(args.path)
        if documents:
            vector_store.upsert(documents)
            print(f"Ingested {len(documents)} documents from YouTube")

    elif args.source == "parts":
        ingester = PartsIngester(args.car_id)
        ingester.ingest(args.path)


if __name__ == "__main__":
    main()
