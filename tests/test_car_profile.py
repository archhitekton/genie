import pytest

from src.car_profile import CarProfile, CarProfileService


@pytest.fixture
def service():
    return CarProfileService()


def test_create_profile(service):
    profile = CarProfile(
        nickname="Test Car",
        vin="TEST123456789",
        make="Lexus",
        model="IS300",
        chassis_code="JCE10R",
        engine_code="2JZ-GE",
    )
    created = service.create(profile)
    assert created.id is not None
    assert created.nickname == "Test Car"
    assert created.vin == "TEST123456789"


def test_get_profile(service):
    profile = CarProfile(
        nickname="Get Test",
        vin="GETTEST123",
        make="Lexus",
        model="IS300",
        chassis_code="JCE10R",
        engine_code="2JZ-GE",
        odometer_km=100000,
    )
    created = service.create(profile)
    retrieved = service.get(str(created.id))
    assert retrieved.id == created.id
    assert retrieved.nickname == "Get Test"
    assert retrieved.odometer_km == 100000


def test_get_by_vin(service):
    profile = CarProfile(
        nickname="VIN Test",
        vin="VINTEST456",
        make="Lexus",
        model="IS300",
        chassis_code="JCE10R",
        engine_code="2JZ-GE",
    )
    created = service.create(profile)
    retrieved = service.get_by_vin("VINTEST456")
    assert retrieved.id == created.id
    assert retrieved.vin == "VINTEST456"


def test_get_profile_not_found(service):
    with pytest.raises(ValueError):
        service.get("00000000-0000-0000-0000-000000000000")


def test_update_profile(service):
    profile = CarProfile(
        nickname="Update Test",
        vin="UPDATETEST",
        make="Lexus",
        model="IS300",
        chassis_code="JCE10R",
        engine_code="2JZ-GE",
        odometer_km=50000,
    )
    created = service.create(profile)
    updated = service.update(str(created.id), odometer_km=150000)
    assert updated.odometer_km == 150000
    assert updated.nickname == "Update Test"


def test_get_system_prompt(service):
    profile = CarProfile(
        nickname="System Prompt Test",
        vin="SYSPROMPT01",
        make="Lexus",
        model="IS300",
        chassis_code="JCE10R",
        engine_code="2JZ-GE",
        displacement_cc=2997,
        power_kw=157,
        transmission="ATM",
        drivetrain="RWD",
        compliance_year=2002,
        colour="Silver",
        odometer_km=120000,
        fuel_type="Petrol",
        recommended_fuel="RON 98",
        tyre_size="215/45R17",
        location="Sydney",
        mechanic_name="Frank",
        bio="Test car",
    )
    created = service.create(profile)
    prompt = service.get_system_prompt(str(created.id))
    assert "GENIE" in prompt
    assert "System Prompt Test" in prompt
    assert "SYSPROMPT01" in prompt
    assert "JCE10R" in prompt
    assert "2JZ-GE" in prompt
    assert "2997cc" in prompt
    assert "157kW" in prompt
    assert "120000km" in prompt


def test_seed_default(service):
    seeded = service.seed_default()
    assert seeded.id is not None
    assert seeded.make == "Lexus"
    assert seeded.model == "IS300"
    assert seeded.engine_code == "2JZ-GE"
    assert seeded.chassis_code == "JCE10R"
    assert seeded.displacement_cc == 2997
