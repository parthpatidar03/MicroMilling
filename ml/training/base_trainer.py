"""
Abstract base class for all trainers.
Concrete Trainer inherits this. 
API and scripts only call BaseTrainer methods.
"""

from abc import ABC, abstractmethod
from pathlib import Path
import torch
from ml.models.base_model import BaseModel


class BaseTrainer(ABC):

    def __init__(self, model: BaseModel, device: torch.device):
        self.model = model
        self.device = device
        self.best_val_accuracy = 0.0
        self.current_epoch = 0
        self.train_history = []

    @abstractmethod
    def train_one_epoch(self, dataloader) -> dict:
        """Train for one epoch. Returns dict with loss and accuracy."""
        pass

    @abstractmethod
    def validate(self, dataloader) -> dict:
        """Validate on val set. Returns dict with loss and accuracy."""
        pass

    @abstractmethod
    def fit(self, dataloaders: dict, epochs: int) -> dict:
        """Full training loop. Returns training history."""
        pass

    def save_best_model(self, val_accuracy: float, save_path: Path) -> bool:
        """Save model if val_accuracy improved. Returns True if saved."""
        if val_accuracy > self.best_val_accuracy:
            self.best_val_accuracy = val_accuracy
            self.model.save(save_path)
            return True
        return False
