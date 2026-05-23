"""
Train the tool wear classification model.

Usage:
    python scripts/train.py

This is the ONLY command needed to retrain when new data is added.
Steps:
    1. Reads data/augmented/ (run augment.py first)
    2. Trains ResNet-18 with transfer learning
    3. Saves best model to ml/models/saved/best_model.pth
    4. API automatically uses new model on next startup
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from ml.config.config import TrainingConfig, ModelConfig, DataConfig
from ml.data.dataloader import get_dataloaders
from ml.models import get_model
from ml.training.trainer import ToolWearTrainer
from ml.training.evaluator import Evaluator
from ml.utils.logger import get_logger

logger = get_logger("train")


def main():
    logger.info("=" * 60)
    logger.info("MicroMilling Tool Wear Classification — Training")
    logger.info("Protocol: Alhadeff et al. 2019")
    logger.info("=" * 60)

    # Device
    if TrainingConfig.DEVICE == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(TrainingConfig.DEVICE)
    logger.info(f"Using device: {device}")

    # Set reproducibility seed
    torch.manual_seed(TrainingConfig.RANDOM_SEED)

    # Load data
    logger.info("Loading datasets...")
    dataloaders = get_dataloaders()
    logger.info(
        f"Train: {len(dataloaders['train'].dataset)} | "
        f"Val: {len(dataloaders['val'].dataset)} | "
        f"Test: {len(dataloaders['test'].dataset)}"
    )

    # Build model
    logger.info(f"Building model: {ModelConfig.BACKBONE}")
    model = get_model(
        backbone_name=ModelConfig.BACKBONE,
        num_classes=ModelConfig.NUM_CLASSES,
        pretrained=ModelConfig.PRETRAINED
    )
    logger.info(f"Parameters: {model.get_num_parameters():,}")

    # Train
    trainer = ToolWearTrainer(model=model, device=device)
    history = trainer.fit(dataloaders, epochs=TrainingConfig.EPOCHS)

    # Final evaluation on test set
    logger.info("\nFinal evaluation on test set:")
    evaluator = Evaluator(model=model, device=device)
    test_metrics = evaluator.evaluate(dataloaders["test"])

    logger.info("\n--- Classification Report ---")
    logger.info("\n" + test_metrics["classification_report"])
    logger.info("-----------------------------")

    logger.info(f"\nBest model saved to: {ModelConfig.model_path()}")
    logger.info("Training complete. Restart the API to use the new model.")


if __name__ == "__main__":
    main()
