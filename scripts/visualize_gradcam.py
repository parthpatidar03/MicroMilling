"""
Grad-CAM (Class Activation Mapping) Visualization Script.
Generates heatmaps showing where the ResNet-18 model is "looking" when making a prediction.

Usage:
    python scripts/visualize_gradcam.py --image data/raw/T2/S1947.jpg
"""

import sys
import os
import argparse
import torch
import cv2
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.config.config import ModelConfig
from ml.models import get_model
from ml.data.augment import get_inference_transform
from ml.utils.logger import get_logger

logger = get_logger("gradcam")


class GradCAM:
    """
    Implements Grad-CAM inside a PyTorch model.
    Registers forward & backward hooks on the last convolutional layer.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        self.target_layer.register_forward_hook(self.forward_hook)
        self.target_layer.register_full_backward_hook(self.backward_hook)

    def forward_hook(self, module, input, output):
        self.activations = output.detach()

    def backward_hook(self, module, grad_input, grad_output):
        # grad_output is a tuple containing gradients with respect to output
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None):
        # 1. Forward pass
        logits = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        # 2. Backward pass targeting the specific class
        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward()

        # 3. Compute weights (Global Average Pooling of gradients)
        # self.gradients shape: (1, Channels, Height, Width)
        gradients = self.gradients[0]  # (Channels, H, W)
        weights = torch.mean(gradients, dim=(1, 2))  # (Channels,)

        # 4. Multiply weights with activations & apply ReLU
        activations = self.activations[0]  # (Channels, H, W)
        heatmap = torch.zeros(activations.shape[1:], dtype=torch.float32)

        for i, w in enumerate(weights):
            heatmap += w * activations[i]

        heatmap = torch.clamp(heatmap, min=0)  # ReLU
        
        # 5. Normalize heatmap
        if heatmap.max() > 0:
            heatmap /= heatmap.max()

        return heatmap.numpy(), class_idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--output_dir", type=str, default="gradcam_outputs", help="Directory to save output")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # 1. Load Model
    model = get_model(
        backbone_name=ModelConfig.BACKBONE,
        num_classes=ModelConfig.NUM_CLASSES,
        pretrained=False
    )
    model_path = ModelConfig.model_path()
    if not model_path.exists():
        logger.error(f"No trained model found at {model_path}. Run train.py first.")
        return

    model.load(model_path, device=str(device))
    model.to(device)
    model.eval()

    # 2. Select Target Layer (last conv layer of ResNet-18)
    # model.backbone.layer4 is the final block layer.
    # The last conv layer is inside the last block (layer4[-1]).
    target_layer = model.backbone.layer4[-1]

    # 3. Initialize GradCAM
    gradcam = GradCAM(model, target_layer)

    # 4. Load and Preprocess Image
    img_path = Path(args.image)
    if not img_path.exists():
        logger.error(f"Image not found at {img_path}")
        return

    img_bgr = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    transform = get_inference_transform()
    augmented = transform(image=img_rgb)
    input_tensor = augmented["image"].unsqueeze(0).to(device)

    # 5. Enable gradients for backward hook (model was loaded in eval mode)
    input_tensor.requires_grad = True

    # 6. Generate Heatmap
    heatmap, pred_class = gradcam.generate(input_tensor)
    class_name = "USABLE" if pred_class == 1 else "NOT_USABLE"

    # 7. Post-process Heatmap
    # Resize to match original image dimensions for overlay
    heatmap_resized = cv2.resize(heatmap, (img_rgb.shape[1], img_rgb.shape[0]))
    heatmap_resized = np.uint8(255 * heatmap_resized)

    # Apply colormap (jet) for red/blue zones
    heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Overlay heatmap on original image
    alpha = 0.4  # Transparency of overlay
    overlayed_img = cv2.addWeighted(img_rgb, 1 - alpha, heatmap_colored, alpha, 0)

    # 8. Create Side-by-Side Image
    # Original (img_bgr) | Overlayed (overlayed_img as BGR)
    img_overlayed_bgr = cv2.cvtColor(overlayed_img, cv2.COLOR_RGB2BGR)
    
    # Concatenate horizontally
    side_by_side = np.hstack((img_bgr, img_overlayed_bgr))

    # Add text label
    text_label = f"Prediction: {class_name}"
    cv2.putText(side_by_side, text_label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    out_path = Path(args.output_dir) / f"{img_path.stem}_gradcam.png"
    os.makedirs(args.output_dir, exist_ok=True)
    cv2.imwrite(str(out_path), side_by_side)

    logger.info(f"Visualized Grad-CAM saved to: {out_path}")
    print(f"\nCreated Grad-CAM visualization for {img_path.name}")
    print(f"   Saved at: {out_path}")


if __name__ == "__main__":
    main()
