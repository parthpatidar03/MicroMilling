"""
Abstract base class for all models.
Any new model MUST inherit this and implement all abstract methods.
This is the contract — API and Trainer only talk to BaseModel, never to
specific implementations like ResNetClassifier directly.
"""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from pathlib import Path


class BaseModel(ABC, nn.Module):
    """
    Abstract base for all tool wear classification models.
    
    To add a new backbone (e.g. EfficientNet):
    1. Create new file: ml/models/efficientnet_classifier.py
    2. class EfficientNetClassifier(BaseModel)
    3. Implement all abstract methods
    4. Change ModelConfig.BACKBONE = "efficientnet_b0"
    That's it. Nothing else changes.
    """

    def __init__(self, num_classes: int, pretrained: bool):
        super().__init__()
        self.num_classes = num_classes
        self.pretrained = pretrained

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Input: image tensor. Output: class logits."""
        pass

    @abstractmethod
    def get_backbone_name(self) -> str:
        """Return human-readable backbone name e.g. 'ResNet-18'"""
        pass

    @abstractmethod
    def get_num_parameters(self) -> int:
        """Return total trainable parameter count."""
        pass

    def save(self, path: Path) -> None:
        """Save model weights to path."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path: Path, device: str = "cpu") -> None:
        """Load model weights from path."""
        state_dict = torch.load(path, map_location=device)
        self.load_state_dict(state_dict)
        self.eval()

    def is_saved(self, path: Path) -> bool:
        """Check if a saved model exists at path."""
        return path.exists()
