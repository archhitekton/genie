"""Test configuration and fixtures."""
import pytest

from src.db import get_client


@pytest.fixture(scope="function", autouse=True)
def cleanup_test_data():
    """Clean up test data before each test."""
    client = get_client()

    # Clean up test profiles (by VIN pattern)
    test_vins = [
        "TEST123456789",
        "GETTEST123",
        "VINTEST456",
        "NOTFOUND789",
        "UPDATETEST",
        "SYSPROMPT01",
        "JTHBP5C2XA5034186",  # seed_default VIN
        "VECTORTEST01",
    ]

    for vin in test_vins:
        try:
            client.table("car_profiles").delete().eq("vin", vin).execute()
        except Exception:
            pass

    yield

    # Cleanup after test
    for vin in test_vins:
        try:
            client.table("car_profiles").delete().eq("vin", vin).execute()
        except Exception:
            pass
