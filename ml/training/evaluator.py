"""
Evaluation metrics calculator.
Computes: accuracy, precision, recall, F1, confusion matrix.

For tool wear classification, RECALL is the most critical metric.
Missing a worn tool (false negative) = machine damage = unacceptable.
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from ml.models.base_model import BaseModel
from ml.utils.logger import get_logger

logger = get_logger(__name__)


class Evaluator:

    def __init__(self, model: BaseModel, device: torch.device):
        self.model = model
        self.device = device

    def evaluate(self, dataloader) -> dict:
        """
        Run full evaluation on a dataloader.
        Returns comprehensive metrics dict.
        """
        self.model.eval()
        all_labels = []
        all_predictions = []
        all_probabilities = []

        with torch.no_grad():
            for batch in dataloader:
                images, labels, _ = batch
                images = images.to(self.device)

                logits = self.model(images)
                probs = torch.softmax(logits, dim=1)
                predictions = logits.argmax(dim=1)

                all_labels.extend(labels.cpu().numpy())
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probs.cpu().numpy())

        y_true = np.array(all_labels)
        y_pred = np.array(all_predictions)

        metrics = {
            "accuracy":  accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall":    recall_score(y_true, y_pred, zero_division=0),
            "f1_score":  f1_score(y_true, y_pred, zero_division=0),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "classification_report": classification_report(
                y_true, y_pred,
                target_names=["NOT_USABLE", "USABLE"]
            )
        }

        self._log_metrics(metrics)
        return metrics

    def _log_metrics(self, metrics: dict) -> None:
        logger.info("=" * 50)
        logger.info("EVALUATION RESULTS")
        logger.info("=" * 50)
        logger.info(f"Accuracy:  {metrics['accuracy']:.4f}  (target: >0.85)")
        logger.info(f"Precision: {metrics['precision']:.4f}  (target: >0.75)")
        logger.info(f"Recall:    {metrics['recall']:.4f}  (target: >0.90) ← MOST IMPORTANT")
        logger.info(f"F1 Score:  {metrics['f1_score']:.4f}  (target: >0.80)")
        logger.info("-" * 50)
        logger.info("Confusion Matrix (rows=actual, cols=predicted):")
        logger.info("             NOT_USABLE  USABLE")
        cm = metrics["confusion_matrix"]
        logger.info(f"NOT_USABLE   {cm[0][0]:>5}       {cm[0][1]:>5}")
        logger.info(f"USABLE       {cm[1][0]:>5}       {cm[1][1]:>5}")
        logger.info("=" * 50)
