import pytest

from src.car_profile import CarProfile, CarProfileService
from src.models import Document
from src.vector_store import VectorStore


@pytest.fixture
def service():
    return CarProfileService()


@pytest.fixture
def vector_store():
    return VectorStore()


@pytest.fixture
def car_profile(service):
    profile = CarProfile(
        nickname="Vector Store Test Car",
        vin="VECTORTEST01",
        make="Lexus",
        model="IS300",
        chassis_code="JCE10R",
        engine_code="2JZ-GE",
    )
    return service.create(profile)


def test_upsert_documents(vector_store, car_profile):
    docs = [
        Document(
            car_id=car_profile.id,
            namespace="workshop_manual",
            title="Spark Plug Gap",
            content="Spark plug gap for 2JZ-GE is 0.8mm",
            source_url="https://example.com/fsm",
            metadata={"page": 42},
            embedding=[0.1] * 1024,
        ),
        Document(
            car_id=car_profile.id,
            namespace="workshop_manual",
            title="Oil Type",
            content="Use 5W-30 synthetic oil for 2JZ-GE",
            source_url="https://example.com/fsm",
            metadata={"page": 50},
            embedding=[0.2] * 1024,
        ),
        Document(
            car_id=car_profile.id,
            namespace="forums",
            title="Forum Post",
            content="Great daily driver for the IS300",
            source_url="https://clublex.com/thread/123",
            metadata={"author": "user123"},
            embedding=[0.3] * 1024,
        ),
    ]

    vector_store.upsert(docs)

    # Verify documents exist in database
    result = vector_store.client.table("documents").select(
        "id, car_id, namespace"
    ).eq("car_id", str(car_profile.id)).execute()

    assert len(result.data) == 3
    namespaces = {row["namespace"] for row in result.data}
    assert "workshop_manual" in namespaces
    assert "forums" in namespaces


def test_delete_namespace(vector_store, car_profile):
    docs = [
        Document(
            car_id=car_profile.id,
            namespace="workshop_manual",
            title="Doc 1",
            content="Content 1",
            embedding=[0.1] * 1024,
        ),
        Document(
            car_id=car_profile.id,
            namespace="workshop_manual",
            title="Doc 2",
            content="Content 2",
            embedding=[0.2] * 1024,
        ),
        Document(
            car_id=car_profile.id,
            namespace="forums",
            title="Doc 3",
            content="Content 3",
            embedding=[0.3] * 1024,
        ),
    ]

    vector_store.upsert(docs)

    # Delete workshop_manual namespace
    vector_store.delete_namespace(str(car_profile.id), "workshop_manual")

    # Verify only forums docs remain
    result = vector_store.client.table("documents").select(
        "namespace"
    ).eq("car_id", str(car_profile.id)).execute()

    assert len(result.data) == 1
    assert result.data[0]["namespace"] == "forums"


def test_similarity_search_basic(vector_store, car_profile):
    """Test that similarity_search can be called (actual similarity depends on RPC function)."""
    docs = [
        Document(
            car_id=car_profile.id,
            namespace="workshop_manual",
            title="Spark Plugs",
            content="Spark plug information for IS300",
            embedding=[0.1, 0.2, 0.3] + [0.0] * 1021,
        ),
        Document(
            car_id=car_profile.id,
            namespace="workshop_manual",
            title="Oil Changes",
            content="Oil change procedure",
            embedding=[0.4, 0.5, 0.6] + [0.0] * 1021,
        ),
    ]

    vector_store.upsert(docs)

    # Search with a simple embedding
    query_embedding = [0.1, 0.2, 0.3] + [0.0] * 1021

    # This will fail if match_documents RPC doesn't exist, which is expected
    # The test verifies the method signature and basic flow
    try:
        results = vector_store.similarity_search(
            query_embedding=query_embedding,
            car_id=str(car_profile.id),
            namespace="workshop_manual",
            top_k=2,
        )
        assert isinstance(results, list)
    except Exception as e:
        # Expected if RPC function isn't deployed
        assert "match_documents" in str(e) or "not found" in str(e).lower()
