"""
ResNet-50 based binary classifier for tool wear detection.
Inherits BaseModel. Pretrained on ImageNet for transfer learning.

Architecture:
    ResNet-50 Backbone (pretrained ImageNet)
        → Remove final FC layer
        → 512-dim feature vector
        → Classification Head: Linear(512,256) → ReLU → Dropout(0.5) → Linear(256,2)
        → Softmax (during inference)

Source: Based on transfer learning approach for small datasets.
Backbone replaces final FC with Identity mapping as per architecture docs.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights

from ml.models.base_model import BaseModel


class ResNet50Classifier(BaseModel):

    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__(num_classes=num_classes, pretrained=pretrained)

        # Load pretrained ResNet-50
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet50(weights=weights)

        # Remove the final classification layer
        # backbone.fc outputs 1000 classes (ImageNet)
        # We replace it with Identity — output is 512-dim feature vector
        backbone.fc = nn.Identity()
        self.backbone = backbone

        # Classification head
        # Takes 512-dim features → binary classification
        self.classifier = nn.Sequential(
            nn.Linear(2048, num_classes * 128),   # 512 → 256
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(num_classes * 128, num_classes)  # 256 → 2
        )

        # Freeze backbone initially for first few epochs
        # Unfreeze during fine-tuning phase
        self._backbone_frozen = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Image tensor of shape (batch, 3, 224, 224)
        Returns:
            logits: Raw scores of shape (batch, 2)
                    [score_not_usable, score_usable]
        """
        features = self.backbone(x)      # (batch, 2048)
        logits = self.classifier(features)  # (batch, 2)
        return logits

    def get_backbone_name(self) -> str:
        return "ResNet-50 (ImageNet pretrained)"

    def get_num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_backbone(self) -> None:
        """Freeze backbone — only train classification head."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self._backbone_frozen = True

    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        self._backbone_frozen = False
