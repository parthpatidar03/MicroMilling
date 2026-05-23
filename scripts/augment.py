"""
Generates augmented dataset from raw images using split_manifest.json.
Run this BEFORE training.

Usage:
    python scripts/augment.py

Input:  data/raw/ + data/labels.csv + data/split_manifest.json
Output: data/augmented/train/ and data/augmented/test/ (40x more images)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import json
import pandas as pd
import numpy as np
from pathlib import Path
import albumentations as A

from ml.config.config import DataConfig
from ml.utils.logger import get_logger

logger = get_logger("augment")

AUGMENT_TRANSFORM = A.Compose([
    A.Resize(DataConfig.IMAGE_SIZE, DataConfig.IMAGE_SIZE),
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=20, p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.GaussNoise(p=0.3),
    A.Blur(blur_limit=3, p=0.2),
])

def augment_dataset():
    labels_csv = DataConfig.LABELS_CSV
    manifest_json = DataConfig.RAW_DIR.parent / "split_manifest.json"
    
    if not manifest_json.exists():
        logger.error("split_manifest.json not found! Run split_manifest.py first.")
        sys.exit(1)
        
    df = pd.read_csv(labels_csv)
    with open(manifest_json, "r") as f:
        manifest = json.load(f)
        
    train_paths = set(manifest.get("train", []))
    test_paths = set(manifest.get("test", []))

    augmented_rows = []

    # Create output directories
    for split in ["train", "test"]:
        (DataConfig.AUGMENTED_DIR / split / "usable").mkdir(parents=True, exist_ok=True)
        (DataConfig.AUGMENTED_DIR / split / "not_usable").mkdir(parents=True, exist_ok=True)

    for _, row in df.iterrows():
        img_rel_path = row["image_path"]
        src_path = DataConfig.RAW_DIR / img_rel_path
        if not src_path.exists():
            logger.warning(f"Image not found: {src_path}")
            continue

        if img_rel_path in train_paths:
            split_dir = "train"
        elif img_rel_path in test_paths:
            split_dir = "test"
        else:
            logger.warning(f"Image {img_rel_path} not in split_manifest! Skipping.")
            continue

        image = cv2.imread(str(src_path))
        if image is None:
            logger.warning(f"Failed to read image: {src_path}")
            continue
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        label_dir = "usable" if row["usable"] == 1 else "not_usable"
        base_name = src_path.stem + "_" + src_path.parent.name

        # Save original (resized)
        orig = cv2.resize(image, (DataConfig.IMAGE_SIZE, DataConfig.IMAGE_SIZE))
        orig_filename = f"{base_name}_orig.jpg"
        orig_path = DataConfig.AUGMENTED_DIR / split_dir / label_dir / orig_filename
        cv2.imwrite(str(orig_path), cv2.cvtColor(orig, cv2.COLOR_RGB2BGR))
        
        augmented_rows.append({
            "image_path": f"{split_dir}/{label_dir}/{orig_filename}",
            "usable": row["usable"],
            "wear_zone": row["wear_zone"],
            "wear_type": row["wear_type"],
            "split": split_dir,
            "original_image": img_rel_path
        })

        # Save augmented versions
        for i in range(DataConfig.AUGMENTATION_MULTIPLIER - 1):
            aug = AUGMENT_TRANSFORM(image=image)["image"]
            aug_filename = f"{base_name}_aug{i:03d}.jpg"
            aug_path = DataConfig.AUGMENTED_DIR / split_dir / label_dir / aug_filename
            cv2.imwrite(str(aug_path), cv2.cvtColor(aug, cv2.COLOR_RGB2BGR))

            augmented_rows.append({
                "image_path": f"{split_dir}/{label_dir}/{aug_filename}",
                "usable": row["usable"],
                "wear_zone": row["wear_zone"],
                "wear_type": row["wear_type"],
                "split": split_dir,
                "original_image": img_rel_path
            })

    aug_df = pd.DataFrame(augmented_rows)
    aug_csv_path = DataConfig.AUGMENTED_DIR / "labels_augmented.csv"
    aug_df.to_csv(aug_csv_path, index=False)

    logger.info("Augmentation complete.")
    logger.info(f"Original labeled images: {len(df)}")
    logger.info(f"Augmented total images: {len(aug_df)}")
    logger.info(f"Saved to: {DataConfig.AUGMENTED_DIR}")

if __name__ == "__main__":
    augment_dataset()
