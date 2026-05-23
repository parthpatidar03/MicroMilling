# MicroMilling Tool Wear Classification System

Classifies micro-milling tool images as USABLE or NOT USABLE.
Based on: Alhadeff et al. 2019 — Protocol for tool wear measurement in micro-milling.
Wear 420–421 (2019) 54–67.

## Quick Start

### 1. Install dependencies
pip install -r requirements.txt
cd server && npm install
cd client && npm install

### 2. Generate augmented dataset
python scripts/augment.py

### 3. Train model
python scripts/train.py

### 4. Start API
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000

### 5. Start server
cd server && node index.js

### 6. Start client
cd client && npm run dev

## Retraining with New Data
1. Add new images to data/raw/T4/ (or any folder)
2. Add rows to data/labels.csv
3. Run: python scripts/augment.py
4. Run: python scripts/train.py
Done. API picks up new model automatically.

## Architecture
See CONSTITUTION.md for complete technical documentation.
