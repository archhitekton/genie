from uuid import uuid4

from src.db import get_client
from src.models import Document


class VectorStore:
    def __init__(self):
        self.client = get_client()

    def upsert(self, docs: list[Document]) -> None:
        if not docs:
            return

        data = []
        for doc in docs:
            data.append(
                {
                    "id": str(doc.id) if doc.id else str(uuid4()),
                    "car_id": str(doc.car_id),
                    "namespace": doc.namespace,
                    "source_url": doc.source_url,
                    "title": doc.title,
                    "content": doc.content,
                    "metadata": doc.metadata,
                    "embedding": doc.embedding,
                }
            )

        self.client.table("documents").upsert(data).execute()

    def similarity_search(
        self,
        query_embedding: list[float],
        car_id: str,
        namespace: str,
        top_k: int = 5,
    ) -> list[Document]:
        result = self.client.rpc(
            "match_documents",
            {
                "query_embedding": query_embedding,
                "match_count": top_k,
                "filter_car_id": car_id,
                "filter_namespace": namespace,
            },
        ).execute()

        docs = []
        for row in result.data:
            # Parse embedding if it's a string (Supabase returns vectors as strings)
            if isinstance(row.get("embedding"), str):
                import json
                row["embedding"] = json.loads(row["embedding"])
            doc = Document(**row)
            docs.append(doc)

        return docs

    def delete_namespace(self, car_id: str, namespace: str) -> None:
        self.client.table("documents").delete().eq("car_id", car_id).eq(
            "namespace", namespace
        ).execute()
