"""
Test prediction on a single image.

Usage:
    python scripts/predict_single.py path/to/image.jpg
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import json
from ml.inference.predictor import ToolWearPredictor


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/predict_single.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read image: {image_path}")
        sys.exit(1)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    predictor = ToolWearPredictor()
    result = predictor.predict(image_rgb)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
