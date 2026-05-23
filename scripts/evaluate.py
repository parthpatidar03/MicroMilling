"""
Evaluate trained model on test set.
Run this to check accuracy without retraining.

Usage:
    python scripts/evaluate.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from ml.config.config import ModelConfig, TrainingConfig
from ml.data.dataloader import get_dataloaders
from ml.models import get_model
from ml.training.evaluator import Evaluator
from ml.utils.logger import get_logger

logger = get_logger("evaluate")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloaders = get_dataloaders()

    model = get_model(
        backbone_name=ModelConfig.BACKBONE,
        num_classes=ModelConfig.NUM_CLASSES,
        pretrained=False
    )

    model_path = ModelConfig.model_path()
    if not model_path.exists():
        logger.error(f"No trained model found at {model_path}. Run train.py first.")
        return

    model.load(model_path, device=str(device))

    evaluator = Evaluator(model=model, device=device)
    metrics = evaluator.evaluate(dataloaders["test"])

    print("\nReport:")
    print(metrics["classification_report"])


if __name__ == "__main__":
    main()
