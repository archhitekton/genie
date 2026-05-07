from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class Document(BaseModel):
    id: Optional[UUID] = None
    car_id: UUID
    namespace: str
    source_url: Optional[str] = None
    title: Optional[str] = None
    content: str
    metadata: Optional[dict] = None
    embedding: Optional[list[float]] = None
    created_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class Part(BaseModel):
    id: Optional[UUID] = None
    car_id: UUID
    part_number: str
    description: Optional[str] = None
    supplier: Optional[str] = None
    price_aud: Optional[float] = None
    url: Optional[str] = None
    in_stock: Optional[bool] = None
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class ChatMessage(BaseModel):
    role: str
    content: str
    timestamp: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)
