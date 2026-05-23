"""
FastAPI application entrypoint.
Loads ML predictor ONCE at startup.
All requests share the same loaded model — no repeated loading.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from api.routes import predict as predict_route
from api.routes import health as health_route
from api.routes.predict import set_predictor as set_predict_predictor
from api.routes.health import set_predictor as set_health_predictor
from ml.inference.predictor import ToolWearPredictor
from ml.config.config import APIConfig
from ml.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup. Clean up on shutdown."""
    logger.info("Starting MicroMilling Tool Wear API...")
    predictor = ToolWearPredictor()
    set_predict_predictor(predictor)
    set_health_predictor(predictor)

    if predictor.is_ready():
        logger.info("Model loaded. API ready.")
    else:
        logger.warning("Model NOT loaded. Run scripts/train.py first.")

    yield
    logger.info("API shutting down.")


app = FastAPI(
    title="MicroMilling Tool Wear Classifier",
    description=(
        "Classifies micro-milling tool images as USABLE or NOT USABLE. "
        "Based on Alhadeff et al. 2019 — Protocol for tool wear measurement in micro-milling. "
        "Wear 420-421 (2019) 54-67."
    ),
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=APIConfig.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.include_router(predict_route.router, tags=["Prediction"])
app.include_router(health_route.router, tags=["Health"])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host=APIConfig.HOST, port=APIConfig.PORT, reload=True)
