"""GET /health — check if API and model are ready."""

from fastapi import APIRouter
from api.schemas.response import HealthResponse

router = APIRouter()
_predictor = None


def set_predictor(predictor):
    global _predictor
    _predictor = predictor


@router.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="ok" if (_predictor and _predictor.is_ready()) else "model_not_loaded",
        model_loaded=_predictor.is_ready() if _predictor else False,
        model_backbone="ResNet-18 (Alhadeff 2019 Protocol)",
        device="cuda" if __import__("torch").cuda.is_available() else "cpu"
    )
