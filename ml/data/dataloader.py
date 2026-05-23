"""
Creates train/val/test DataLoader splits from the full dataset.
Uses split-aware stratification to guarantee zero data leakage.
"""

import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from ml.data.dataset import ToolWearDataset
from ml.data.augment import get_train_transform, get_val_transform
from ml.config.config import DataConfig, TrainingConfig

def get_dataloaders() -> dict:
    """
    Returns dict of DataLoaders: {"train": ..., "val": ..., "test": ...}
    
    Prevents leakage by doing Train/Val/Test splitting grouped by the ORIGINAL 
    images before applying augments. The test split is fixed by split_manifest.json (via augment.py).
    """
    df = pd.read_csv(DataConfig.AUGMENTED_DIR / 'labels_augmented.csv')

    # Test split is already determined by split_manifest
    test_df = df[df['split'] == 'test']
    
    # Train split needs to be further divided into train and val based on original images
    train_manifest_df = df[df['split'] == 'train']
    orig_train_images = train_manifest_df[['original_image', 'usable']].drop_duplicates()
    
    # Split the original train images into train and val mathematically relative to config
    val_fraction = DataConfig.VAL_SPLIT / (DataConfig.TRAIN_SPLIT + DataConfig.VAL_SPLIT)
    
    train_orig, val_orig = train_test_split(
        orig_train_images['original_image'],
        test_size=val_fraction,
        stratify=orig_train_images['usable'],
        random_state=TrainingConfig.RANDOM_SEED
    )
    
    train_df = train_manifest_df[train_manifest_df['original_image'].isin(train_orig)]
    val_df = train_manifest_df[train_manifest_df['original_image'].isin(val_orig)]

    # Create datasets directly from filtered dataframes
    train_dataset = ToolWearDataset(
        dataframe=train_df,
        images_dir=DataConfig.AUGMENTED_DIR,
        transform=get_train_transform(),
        split="train"
    )
    val_dataset = ToolWearDataset(
        dataframe=val_df,
        images_dir=DataConfig.AUGMENTED_DIR,
        transform=get_val_transform(),
        split="val"
    )
    test_dataset = ToolWearDataset(
        dataframe=test_df,
        images_dir=DataConfig.AUGMENTED_DIR,
        transform=get_val_transform(),
        split="test"
    )

    return {
        "train": DataLoader(
            train_dataset,
            batch_size=TrainingConfig.BATCH_SIZE,
            shuffle=True,
            num_workers=0,        # 0 for Windows compatibility
            pin_memory=False
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=TrainingConfig.BATCH_SIZE,
            shuffle=False,
            num_workers=0
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=TrainingConfig.BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )
    }
