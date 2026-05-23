import torch
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.models.resnet_classifier import ResNetClassifier
from ml.config.config import ModelConfig

def create_mock_weights():
    os.makedirs(os.path.dirname(ModelConfig.model_path()), exist_ok=True)
    model = ResNetClassifier(num_classes=2)
    torch.save(model.state_dict(), ModelConfig.model_path())
    print(f"Mock weights saved to {ModelConfig.model_path()}")

if __name__ == "__main__":
    create_mock_weights()
