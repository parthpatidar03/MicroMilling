"""POST /predict endpoint — accepts image, returns verdict."""

import cv2
import numpy as np
import tempfile
import os
from fastapi import APIRouter, File, UploadFile, HTTPException
from api.schemas.response import PredictionResponse

router = APIRouter()

# Predictor injected at startup via dependency
_predictor = None


def set_predictor(predictor):
    global _predictor
    _predictor = predictor


@router.post("/predict", response_model=PredictionResponse)
async def predict_tool_wear(file: UploadFile = File(...)):
    """
    Upload a microscope image of a micro-milling tool.
    Returns usability classification with wear details.
    Based on Alhadeff et al. 2019 protocol.
    """
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Predictor not initialized")

    # Validate file type
    allowed = [".jpg", ".jpeg", ".png", ".bmp"]
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"File type {ext} not allowed. Use: {allowed}"
        )

    # Save to temp file (cv2.imread needs filesystem path)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            content = await file.read()
            if len(content) > 5 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="File too large. Maximum size is 5MB.")
            tmp.write(content)
            tmp_path = tmp.name

        # Read image
        image_bgr = cv2.imread(tmp_path)
        if image_bgr is None:
            raise HTTPException(status_code=400, detail="Could not read image file")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # Run prediction
        result = _predictor.predict(image_rgb)

        return PredictionResponse(**result)

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
