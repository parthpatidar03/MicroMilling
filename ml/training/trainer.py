"""
Concrete training implementation.
Handles: training loop, validation, early stopping,
learning rate scheduling, and best model checkpointing.
"""

import torch
import torch.nn as nn
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from ml.training.base_trainer import BaseTrainer
from ml.models.base_model import BaseModel
from ml.config.config import TrainingConfig, ModelConfig
from ml.utils.logger import get_logger
from ml.training.losses import FocalLoss

logger = get_logger(__name__)


class ToolWearTrainer(BaseTrainer):

    def __init__(self, model: BaseModel, device: torch.device):
        super().__init__(model, device)
        self.model = self.model.to(device)

        # Loss function
        if  TrainingConfig.LOSS_FUNCTION == "focal":
            self.criterion = FocalLoss(gamma=2.0, alpha=0.25)
        else:
            self.criterion = nn.CrossEntropyLoss()

        # Optimizer
        if TrainingConfig.OPTIMIZER == "adam":
            self.optimizer = Adam(
                self.model.parameters(),
                lr=TrainingConfig.LEARNING_RATE,
                weight_decay=TrainingConfig.WEIGHT_DECAY
            )
        else:
            self.optimizer = SGD(
                self.model.parameters(),
                lr=TrainingConfig.LEARNING_RATE,
                weight_decay=TrainingConfig.WEIGHT_DECAY
            )

        # Learning rate scheduler
        # Reduces LR when validation loss plateaus
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="max",           # maximize val accuracy
            patience=TrainingConfig.LR_PATIENCE,
            factor=0.5
        )

        # Early stopping counter
        self._no_improve_count = 0

    def train_one_epoch(self, dataloader) -> dict:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in tqdm(dataloader, desc=f"Epoch {self.current_epoch} Train"):
            images, labels, _ = batch
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        return {
            "loss": total_loss / len(dataloader),
            "accuracy": correct / total
        }

    def validate(self, dataloader) -> dict:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in dataloader:
                images, labels, _ = batch
                images = images.to(self.device)
                labels = labels.to(self.device)

                logits = self.model(images)
                loss = self.criterion(logits, labels)

                total_loss += loss.item()
                predictions = logits.argmax(dim=1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)

        return {
            "loss": total_loss / len(dataloader),
            "accuracy": correct / total
        }

    def fit(self, dataloaders: dict, epochs: int) -> dict:
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

        # Phase 1 (epochs 1-5): Freeze backbone, train head only
        logger.info("Phase 1: Training classification head only (backbone frozen)")
        self.model.freeze_backbone()

        # Phase 2 (epochs 6+): Unfreeze and fine-tune everything
        for epoch in range(1, epochs + 1):
            self.current_epoch = epoch

            if epoch == 6:
                logger.info("Phase 2: Unfreezing backbone for full fine-tuning")
                self.model.unfreeze_backbone()

            train_metrics = self.train_one_epoch(dataloaders["train"])
            val_metrics = self.validate(dataloaders["val"])

            history["train_loss"].append(train_metrics["loss"])
            history["train_acc"].append(train_metrics["accuracy"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_acc"].append(val_metrics["accuracy"])

            # Update LR scheduler
            self.scheduler.step(val_metrics["accuracy"])

            # Save best model
            saved = self.save_best_model(
                val_metrics["accuracy"],
                ModelConfig.model_path()
            )

            logger.info(
                f"Epoch {epoch}/{epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Train Acc: {train_metrics['accuracy']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Acc: {val_metrics['accuracy']:.4f} | "
                f"{'✓ Saved' if saved else ''}"
            )

            # Early stopping
            if not saved:
                self._no_improve_count += 1
                if self._no_improve_count >= TrainingConfig.EARLY_STOP_PATIENCE:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
            else:
                self._no_improve_count = 0

        return history
