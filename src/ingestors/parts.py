"""Parts catalog ingester."""
import json

from src.db import get_client


class PartsIngester:
    """Load parts from fixture JSON into parts table."""

    def __init__(self, car_id: str):
        self.car_id = car_id
        self.client = get_client()

    def ingest(self, file_path: str) -> None:
        """Load parts JSON and insert into parts table."""
        try:
            with open(file_path) as f:
                parts_data = json.load(f)

            # Insert parts
            for part in parts_data:
                part["car_id"] = self.car_id
                self.client.table("parts").insert(part).execute()

            print(f"Ingested {len(parts_data)} parts from {file_path}")
        except Exception as e:
            print(f"Error ingesting parts from {file_path}: {e}")
