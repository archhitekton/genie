from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from src.db import get_client


class CarProfile(BaseModel):
    id: Optional[UUID] = None
    nickname: str
    vin: str
    registration: Optional[str] = None
    compliance_year: Optional[int] = None
    make: str
    model: str
    chassis_code: str
    engine_code: str
    displacement_cc: Optional[int] = None
    power_kw: Optional[int] = None
    transmission: Optional[str] = None
    drivetrain: Optional[str] = None
    body_style: Optional[str] = None
    colour: Optional[str] = None
    odometer_km: Optional[int] = None
    fuel_type: Optional[str] = None
    recommended_fuel: Optional[str] = None
    tyre_size: Optional[str] = None
    location: Optional[str] = None
    owner_name: Optional[str] = None
    mechanic_name: Optional[str] = None
    mechanic_phone: Optional[str] = None
    avatar_url: Optional[str] = None
    bio: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class CarProfileService:
    def __init__(self):
        self.client = get_client()

    def create(self, profile: CarProfile) -> CarProfile:
        data = profile.model_dump(exclude={"id", "created_at", "updated_at"})
        result = self.client.table("car_profiles").insert(data).execute()
        return CarProfile(**result.data[0])

    def get(self, car_id: str) -> CarProfile:
        result = self.client.table("car_profiles").select("*").eq("id", car_id).execute()
        if not result.data:
            raise ValueError(f"Car profile with id {car_id} not found")
        return CarProfile(**result.data[0])

    def get_by_vin(self, vin: str) -> CarProfile:
        result = self.client.table("car_profiles").select("*").eq("vin", vin).execute()
        if not result.data:
            raise ValueError(f"Car profile with VIN {vin} not found")
        return CarProfile(**result.data[0])

    def update(self, car_id: str, **kwargs) -> CarProfile:
        result = (
            self.client.table("car_profiles")
            .update(kwargs)
            .eq("id", car_id)
            .execute()
        )
        if not result.data:
            raise ValueError(f"Car profile with id {car_id} not found")
        return CarProfile(**result.data[0])

    def get_system_prompt(self, car_id: str) -> str:
        profile = self.get(car_id)
        return (
            f"You are GENIE, an expert mechanic assistant. You are helping with:\n\n"
            f"🚗 {profile.nickname} — {profile.compliance_year} {profile.make} {profile.model}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"VIN:          {profile.vin}\n"
            f"Chassis:      {profile.chassis_code}\n"
            f"Engine:       {profile.engine_code} "
            f"{profile.displacement_cc}cc {profile.power_kw}kW\n"
            f"Transmission: {profile.transmission} | Drive: {profile.drivetrain}\n"
            f"Compliance:   {profile.compliance_year} | Colour: {profile.colour}\n"
            f"Odometer:     {profile.odometer_km}km\n"
            f"Fuel:         {profile.fuel_type} — Recommended: {profile.recommended_fuel}\n"
            f"Tyres:        {profile.tyre_size}\n"
            f"Location:     {profile.location}\n"
            f"Mechanic:     {profile.mechanic_name} {profile.mechanic_phone}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"{profile.bio}\n\n"
            f"Answer only from the provided context. Always cite your sources."
        )

    def seed_default(self) -> CarProfile:
        default_profile = CarProfile(
            nickname="The Beast",
            vin="JTHBP5C2XA5034186",
            registration="ABC123",
            compliance_year=2002,
            make="Lexus",
            model="IS300",
            chassis_code="JCE10R",
            engine_code="2JZ-GE",
            displacement_cc=2997,
            power_kw=157,
            transmission="ATM",
            drivetrain="RWD",
            body_style="Sedan",
            colour="Silver",
            odometer_km=150000,
            fuel_type="Petrol",
            recommended_fuel="RON 98",
            tyre_size="215/45R17",
            location="Sydney, Australia",
            owner_name="Pubudu",
            mechanic_name="Frank",
            mechanic_phone="+61 2 XXXX XXXX",
            avatar_url=None,
            bio="2JZ daily. Full OEM maintenance. Daily driver with occasional weekend cruises.",
        )
        return self.create(default_profile)
