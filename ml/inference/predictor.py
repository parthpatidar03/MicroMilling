"""
Concrete predictor implementation.
Loads trained model once → accepts images → returns structured JSON.

Design:
- Loads model ONCE at startup (singleton pattern via FastAPI lifespan)
- Thread-safe for concurrent API requests
- If model file not found, returns informative error (not crash)
- Maps raw logits → paper-backed protocol labels
"""

import torch
import numpy as np
from pathlib import Path

from ml.inference.base_predictor import BasePredictor
from ml.models import get_model
from ml.data.augment import get_inference_transform
from ml.config.config import ModelConfig, ProtocolConfig
from ml.utils.protocol_mapper import ProtocolMapper
from ml.utils.logger import get_logger

logger = get_logger(__name__)


class ToolWearPredictor(BasePredictor):

    def __init__(self):
        self.model = None
        self.device = self._get_device()
        self.transform = get_inference_transform()
        self.protocol_mapper = ProtocolMapper()
        self._load_model()

    def _get_device(self) -> torch.device:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Predictor using device: {device}")
        return device

    def _load_model(self) -> None:
        model_path = ModelConfig.model_path()
        if not model_path.exists():
            logger.warning(
                f"Model weights not found at {model_path}. "
                f"Run scripts/train.py first."
            )
            return

        self.model = get_model(
            backbone_name=ModelConfig.BACKBONE,
            num_classes=ModelConfig.NUM_CLASSES,
            pretrained=False   # Loading saved weights, not ImageNet
        )
        self.model.load(model_path, device=str(self.device))
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"Model loaded from {model_path}")

    def is_ready(self) -> bool:
        return self.model is not None

    def predict(self, image: np.ndarray) -> dict:
        """
        Args:
            image: RGB numpy array (H, W, 3)
        Returns:
            Structured prediction dict with paper-backed labels
        """
        if not self.is_ready():
            # Try reloading in case model was just trained
            self._load_model()
            if not self.is_ready():
                return {
                    "error": "Model not trained yet. Run scripts/train.py first.",
                    "usable": None,
                    "confidence": 0.0
                }

        # Preprocess image
        augmented = self.transform(image=image)
        tensor = augmented["image"].unsqueeze(0).to(self.device)  # (1, 3, 224, 224)

        # Inference
        with torch.no_grad():
            logits = self.model(tensor)                # (1, 2)
            probs = torch.softmax(logits, dim=1)[0]    # (2,)
            pred_class = logits.argmax(dim=1).item()   # 0 or 1

        prob_not_usable = float(probs[0])
        prob_usable = float(probs[1])
        confidence = max(prob_usable, prob_not_usable)
        usable = pred_class == 1

        # Map to protocol labels
        protocol_info = self.protocol_mapper.get_protocol_info(
            usable=usable,
            confidence=confidence
        )

        return {
            "usable": usable,
            "confidence": round(confidence, 4),
            "probability_usable": round(prob_usable, 4),
            "probability_not_usable": round(prob_not_usable, 4),
            "wear_zone": protocol_info["wear_zone"],
            "wear_type": protocol_info["wear_type"],
            "recommendation": protocol_info["recommendation"],
            "protocol_reference": ProtocolConfig.PAPER_CITATION
        }
