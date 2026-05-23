"""Pydantic response models — defines API contract."""

from pydantic import BaseModel
from typing import Optional


class PredictionResponse(BaseModel):
    usable: Optional[bool]
    confidence: float
    probability_usable: float
    probability_not_usable: float
    wear_zone: str
    wear_type: str
    recommendation: str
    protocol_reference: str
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_backbone: str
    device: str
