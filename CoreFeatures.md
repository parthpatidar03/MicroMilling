# Core Features & Engineering Decisions

This document tracks the significant technical tradeoffs, math-backed reasoning, and structural decisions made during the development of the MicroMilling Tool Wear Classification model. Use this to prepare for your project presentation and defense!

## 1. Zero-Leakage Stratified Dataset Splitting
* **The Problem:** 
  Initially, the dataset augmentation (making 40 copies of an image) happened *before* the dataset was split into Training and Testing sets. This caused "Data Leakage"—an augmented copy of an image could end up in both the Train and Test sets! The model would just "memorize" the image instead of actually learning to detect wear, leading to artificially inflated accuracy scores.
* **The Decision:**
  We completely rewrote the pipeline so the 28 raw original images are partitioned (`split_manifest.json`) *before* augmentation. The Datasets class strictly separates augmented clusters so that an image the model trains on will **never** have a sibling copy in the test verification set.

## 2. Math-Backed Pixel Calibration (Wear Measurement)
* **The Problem:**
  The `labels.csv` was originally created via visual human inspection, which is subjective and unscientific. We needed a way to prove *why* a tool was "usable" or "not usable."
* **The Decision:**
  We implemented an orientation-independent computer vision script (`reclassify_labels.py`) based on the Alhadeff et al. 2019 protocol. 
  - We used untouched reference images (`S0`) to map pixels to the known **500μm** tool diameter.
  - Using edge detection, we measured the dark Flank Wear band (VB) in pixels, converted it to micrometers (μm).
  - We empirically set a **50μm** threshold. If `VB > 50μm`, we mathematically flag it as `NOT_USABLE`.

## 3. Focal Loss to Combat Dataset Imbalance
* **The Problem:** 
  After generating our mathematically correct labels, the test targets were highly imbalanced (e.g., 200 USABLE vs 80 NOT_USABLE). Standard **Cross-Entropy Loss** caused the model to become "lazy." It achieved 71% accuracy simply by refusing to learn and predicting the majority class (`USABLE`) 100% of the time, leading to `0.0` Precision for the `NOT_USABLE` class.
* **The Decision:**
  We swapped the learning objective to **Focal Loss** in `config.py`. Focal loss adds a scaling factor `(1 - pt)^γ` that mathematically squashes the gradient reward for easy, already-learned examples (the majority `USABLE` class). This forces the neural network's backpropagation algorithms to heavily focus on the "hard" minority examples it gets wrong, forcing it to actually learn the geometrical features of a worn out tool.

## 4. ResNet-50 Backbone Upgrade (Deeper Neural Network)
* **The Problem:**
  With Focal Loss enabled, the model started actually attempting to classify both classes, but accuracy dropped to 54%. The ResNet-18 backbone (18 layers, ~11M parameters) was too shallow to learn the complex, subtle micro-texture patterns of flank wear from only 28 original images.
* **The Decision:**
  We upgraded the backbone from **ResNet-18** to **ResNet-50** (50 layers, ~25M parameters). The key architectural difference is that ResNet-50 outputs a **2048-dimensional** feature vector instead of ResNet-18's 512-dimensional vector. This gives the classification head 4x more visual information to work with. The deeper layers are critical because early layers only detect simple edges and colors, while the additional 32 layers in ResNet-50 can learn complex geometric textures — exactly what distinguishes a worn cutting edge from a sharp one.
