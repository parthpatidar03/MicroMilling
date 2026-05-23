# Implementation Tasks: Project Readiness Check

## Setup & Foundational
- [x] 1. Update data classification script (`reclassify_labels.py` / `plot_wear_curve.py`) with 50μm threshold and CSV export.
- [x] 2. Run the classification script to update `data/labels.csv` and regenerate `wear_curve.png`.
- [x] 3. Create and run `scripts/verify_labels.py` to assert data integrity of the new labels.
- [x] 4. Create and run `scripts/split_manifest.py` to stratify and split the 28 originals before augmentation.

## Data Pipeline Rewrite
- [x] 5. Rewrite `scripts/augment.py` to read `split_manifest.json` and generate fixed `data/augmented/train/` + `data/augmented/test/` sets.
- [x] 6. Update `ml/config/config.py` augmenting paths and size limits.
- [x] 7. Rewrite `ml/data/dataloader.py` to use the fixed train/test directory structure without random cross-contamination.

## API & Backend Size Limits
- [x] 8. Update FastAPI `api/routes/predict.py` with a hard 5MB size limit (HTTP 413).
- [x] 9. Update Express JS `server/routes/predict.js` with Multer 5MB size limit and error handler.

## Verification
- [x] 10. Update `scripts/train.py` to print the full classification report (with confusion matrix).
- [x] 11. Run full end-to-end model training to verify pipeline stability and evaluate performance against the math-backed labels.
