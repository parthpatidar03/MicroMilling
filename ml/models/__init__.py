"""
Model registry — maps config string to model class.
To add a new model:
1. Create the class file
2. Import it here
3. Add to MODEL_REGISTRY
4. Change ModelConfig.BACKBONE in config.py
Zero other changes needed.
"""

#from ml.models.resnet_classifier import ResNetClassifier
from ml.models.resnet50_classifier import ResNet50Classifier

MODEL_REGISTRY = {
    "resnet50": ResNet50Classifier,
    # Future models — add here:
    # "resnet50": ResNet50Classifier,
    # "efficientnet_b0": EfficientNetClassifier,
}


def get_model(backbone_name: str, num_classes: int, pretrained: bool):
    """
    Factory function. Returns instantiated model from config string.
    Usage: model = get_model("resnet18", num_classes=2, pretrained=True)
    """
    if backbone_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown backbone: '{backbone_name}'. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[backbone_name](
        num_classes=num_classes,
        pretrained=pretrained
    )
