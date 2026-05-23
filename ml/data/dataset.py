"""
PyTorch Dataset for tool wear images.
Reads images from disk using labels.csv as the manifest.
Completely decoupled — does not know about models or training.

CSV format:
    image_path,usable,wear_zone,wear_type,confidence,notes
    T1/S0.jpg,1,1,none,HIGH,Reference tool T1
"""

import os
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
from typing import Optional, Callable, Tuple
import torch


class ToolWearDataset(Dataset):
    """
    Loads tool wear images and labels from CSV manifest.
    
    Args:
        csv_path: Path to labels.csv
        images_dir: Root directory containing T1/, T2/, T3/ folders
        transform: Albumentations transform pipeline (optional)
        split: "train", "val", or "test"
    """

    def __init__(
        self,
        csv_path: Optional[Path] = None,
        dataframe: Optional[pd.DataFrame] = None,
        images_dir: Optional[Path] = None,
        transform: Optional[Callable] = None,
        split: str = "train"
    ):
        self.images_dir = Path(images_dir) if images_dir else None
        self.transform = transform
        self.split = split

        if dataframe is not None:
            df = dataframe.copy()
        elif csv_path is not None:
            df = pd.read_csv(csv_path)
        else:
            raise ValueError("Must provide either csv_path or dataframe")

        # Validate required columns
        required = ["image_path", "usable", "wear_zone", "wear_type"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"labels missing columns: {missing}")

        self.data = df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, dict]:
        row = self.data.iloc[idx]

        # Build full image path
        img_path = self.images_dir / row["image_path"]

        # Read image with OpenCV (BGR) → convert to RGB
        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Apply augmentation/transform pipeline
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        # Label: binary (0 = NOT USABLE, 1 = USABLE)
        label = int(row["usable"])

        # Metadata for evaluation and debugging
        metadata = {
            "image_path": str(row["image_path"]),
            "wear_zone": int(row["wear_zone"]),
            "wear_type": str(row["wear_type"]),
            "confidence": str(row.get("confidence", "UNKNOWN")),
        }

        return image, label, metadata

    def get_class_counts(self) -> dict:
        """Returns count of each class for imbalance detection."""
        counts = self.data["usable"].value_counts().to_dict()
        return {
            "USABLE": counts.get(1, 0),
            "NOT_USABLE": counts.get(0, 0)
        }
