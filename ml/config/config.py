"""
Central configuration for MicroMilling Tool Wear Classification.
Change settings HERE only. Everything else reads from this file.
Based on: Alhadeff et al. 2019 - Protocol for tool wear measurement in micro-milling
"""

import os
from pathlib import Path

# Project root — all paths relative to this
ROOT_DIR = Path(__file__).parent.parent.parent


class DataConfig:
    """All data-related settings."""
    RAW_DIR = ROOT_DIR / "data" / "raw"
    AUGMENTED_DIR = ROOT_DIR / "data" / "augmented"
    LABELS_CSV = ROOT_DIR / "data" / "labels.csv"

    # Train / Validation / Test split ratios (must sum to 1.0)
    TRAIN_SPLIT = 0.70
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15

    # Augmentation multiplier per image
    # 28 images × 40 = 1120 total images
    AUGMENTATION_MULTIPLIER = 40

    # Image settings for ResNet-18
    IMAGE_SIZE = 224       # ResNet-18 requires 224×224
    IMAGE_CHANNELS = 3     # RGB

    # ImageNet normalization (required for pretrained ResNet)
    NORMALIZE_MEAN = [0.485, 0.456, 0.406]
    NORMALIZE_STD = [0.229, 0.224, 0.225]


class ModelConfig:
    """All model architecture settings."""
    # Change this ONE LINE to swap backbone
    # Options: "resnet18", "resnet50", "efficientnet_b0"
    BACKBONE = "resnet50"

    # Use ImageNet pretrained weights — critical for small datasets
    PRETRAINED = True

    # Binary classification: 0=NOT_USABLE, 1=USABLE
    NUM_CLASSES = 2

    # Classification head architecture: 512 → 256 → 2
    HEAD_HIDDEN_DIM = 256
    DROPOUT_RATE = 0.5

    # Where to save trained weights
    SAVE_DIR = ROOT_DIR / "ml" / "models" / "saved"
    MODEL_FILENAME = "best_model.pth"
    CHECKPOINT_FILENAME = "checkpoint.pth"

    @classmethod
    def model_path(cls):
        return cls.SAVE_DIR / cls.MODEL_FILENAME


class TrainingConfig:
    """All training hyperparameters."""
    EPOCHS = 50
    BATCH_SIZE = 2           # Reduced to avoid memory/segmentation faults
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4      # L2 regularization
    LR_PATIENCE = 5          # Reduce LR after 5 epochs no improvement
    EARLY_STOP_PATIENCE = 10 # Stop after 10 epochs no improvement

    # Device: automatically uses GPU if available
    DEVICE = "auto"          # "auto", "cpu", "cuda"

    # Loss function
    # "crossentropy" for balanced dataset
    # "focal" if class imbalance occurs in future
    LOSS_FUNCTION = "focal"

    # Optimizer
    OPTIMIZER = "adam"       # "adam" or "sgd"

    # Seed for reproducibility
    RANDOM_SEED = 42


class ProtocolConfig:
    """
    Industry standard values from Alhadeff et al. 2019.
    Used for classification thresholds and output labeling.
    """
    # Standard micro-mill diameter (industry standard)
    TOOL_DIAMETER_MM = 0.5

    # Tool life criterion: face wear > 0.2D = catastrophic failure
    # Source: Alhadeff et al. 2019, Section 3.7
    CATASTROPHIC_THRESHOLD = 0.2  # 0.2 × D

    # Wear zone labels
    # Source: Alhadeff et al. 2019, Section 3.9
    ZONE_LABELS = {
        1: "Zone I - Rapid Initial Wear (Run-in)",
        2: "Zone II - Steady State Wear",
        3: "Zone III - Rapid Wear Before Failure"
    }

    # Wear type labels
    # Source: Alhadeff et al. 2019, Table 1
    WEAR_TYPE_LABELS = {
        "none":     "No visible wear",
        "VB1":      "Flank Wear - uniform worn band on flank face",
        "VB1+KT1":  "Flank Wear + Face Wear on rake face only",
        "KT2+CH":   "Face Wear intersecting flank + Chipping on cutting edge",
        "CH":        "Chipping - breaking away of cutting edge fragments",
        "CF":        "Catastrophic Failure - loss of tooth or shaft fracture"
    }

    # Recommendation messages per usability
    RECOMMENDATIONS = {
        1: "Tool is USABLE. Continue machining. Monitor wear progression.",
        0: "Tool is NOT USABLE. Replace immediately to prevent part damage."
    }

    # Paper citation for outputs
    PAPER_CITATION = "Alhadeff et al. 2019, Wear 420-421:54-67"


class APIConfig:
    """FastAPI server settings."""
    HOST = "0.0.0.0"
    PORT = 8000
    ALLOWED_ORIGINS = [
        "http://localhost:5173",   # Vite dev server
        "http://localhost:3000",   # Express server
        "http://localhost:4000",
    ]
    MAX_FILE_SIZE_MB = 5
    ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]


class ServerConfig:
    """Express.js proxy server settings."""
    PORT = 3000
    ML_API_URL = f"http://localhost:{APIConfig.PORT}"
    UPLOAD_DIR = "uploads"
    MAX_FILE_SIZE_MB = 5


class ClientConfig:
    """React frontend settings."""
    PORT = 5173
    API_BASE_URL = f"http://localhost:{ServerConfig.PORT}"
