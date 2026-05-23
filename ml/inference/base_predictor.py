"""
Abstract base predictor.
API only calls BasePredictor methods.
Never knows which model is inside.
"""

from abc import ABC, abstractmethod
from pathlib import Path
import numpy as np


class BasePredictor(ABC):

    @abstractmethod
    def predict(self, image: np.ndarray) -> dict:
        """
        Given a raw RGB image numpy array, return prediction dict.
        
        Returns:
            {
                "usable": bool,
                "confidence": float,
                "wear_zone": str,
                "wear_type": str,
                "recommendation": str,
                "protocol_reference": str
            }
        """
        pass

    @abstractmethod
    def is_ready(self) -> bool:
        """Returns True if model is loaded and ready for inference."""
        pass
