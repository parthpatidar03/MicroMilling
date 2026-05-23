"""
Augmentation pipelines using Albumentations.
Training pipeline applies random transforms to expand small dataset.
Validation/Test pipeline applies only deterministic transforms.

Why Albumentations:
- C++ backend = faster than torchvision transforms
- Designed for microscopy/medical images
- Handles numpy arrays directly from OpenCV
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
from ml.config.config import DataConfig


def get_train_transform() -> A.Compose:
    """
    Stochastic augmentation pipeline for training.
    Simulates varying microscope conditions and tool orientations.
    
    Transforms chosen specifically for microscope images:
    - HorizontalFlip: Tool can be oriented either way in chuck
    - Rotate(±15°): Slight angular variation in mounting
    - BrightnessContrast: Microscope illumination variation
    - GaussNoise: Camera sensor noise simulation
    - No vertical flip: Would be physically unrealistic
    """
    return A.Compose([
        A.Resize(DataConfig.IMAGE_SIZE, DataConfig.IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.4),
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.4
        ),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        A.Blur(blur_limit=3, p=0.2),
        A.Normalize(
            mean=DataConfig.NORMALIZE_MEAN,
            std=DataConfig.NORMALIZE_STD
        ),
        ToTensorV2()
    ])


def get_val_transform() -> A.Compose:
    """
    Deterministic pipeline for validation and test.
    Only resize and normalize — no random transforms.
    Ensures reproducible evaluation results.
    """
    return A.Compose([
        A.Resize(DataConfig.IMAGE_SIZE, DataConfig.IMAGE_SIZE),
        A.Normalize(
            mean=DataConfig.NORMALIZE_MEAN,
            std=DataConfig.NORMALIZE_STD
        ),
        ToTensorV2()
    ])


def get_inference_transform() -> A.Compose:
    """
    For production inference on new images.
    Same as val_transform — deterministic, no randomness.
    """
    return get_val_transform()
