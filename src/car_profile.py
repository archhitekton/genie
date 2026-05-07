from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict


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
        pass

    def create(self, profile: CarProfile) -> CarProfile:
        raise NotImplementedError("T2: Implement car profile creation")

    def get(self, car_id: str) -> CarProfile:
        raise NotImplementedError("T2: Implement car profile retrieval")

    def get_by_vin(self, vin: str) -> CarProfile:
        raise NotImplementedError("T2: Implement VIN-based retrieval")

    def update(self, car_id: str, **kwargs) -> CarProfile:
        raise NotImplementedError("T2: Implement car profile update")

    def get_system_prompt(self, car_id: str) -> str:
        raise NotImplementedError("T2: Implement system prompt generation")

    def seed_default(self) -> CarProfile:
        raise NotImplementedError("T2: Implement default car seeding")
