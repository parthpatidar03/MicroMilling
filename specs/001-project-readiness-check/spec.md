# Feature Specification: Project Readiness Check

**Feature Branch**: `001-project-readiness-check`  
**Created**: 2026-03-12  
**Status**: Clarified  
**Input**: User description: "i mean is project fully ready..?"

## User Scenarios & Testing *(mandatory)*

### User Story 1 - End-to-End Image Classification Evaluation (Priority: P1)

As a system validator, I want to upload a microscope image of a micro-milling tool so that I can verify the complete data pipeline, ML inference, and UI rendering are functioning correctly and returning the expected paper-backed results.

**Why this priority**: Validating the primary capability of the system (end-to-end classification) is the most critical aspect of confirming project readiness.

**Independent Test**: Can be fully tested by dragging an image into the React frontend and observing the result card populating with valid metrics.

**Acceptance Scenarios**:

1. **Given** the system is fully running, **When** the user uploads a valid tool image, **Then** the UI displays the verdict (USABLE/NOT USABLE), confidence %, wear zone, wear type, and recommendation within 5 seconds.
2. **Given** the user is viewing the result card, **When** the result is "USABLE", **Then** the interface is styled with green success indicators.

---

### User Story 2 - Invalid Input Handling (Priority: P2)

As a system validator, I want the system to gracefully reject invalid files so that I can confirm robust error handling is in place across the frontend and backend.

**Why this priority**: Proper error handling ensures the system won't crash when end users inevitably make mistakes, which is a key component of production readiness.

**Independent Test**: Can be tested by attempting to upload a PDF or text file to the UI.

**Acceptance Scenarios**:

1. **Given** the user is on the upload screen, **When** they attempt to upload a non-image file (.pdf, .txt), **Then** the upload is rejected and a clear error message is displayed detailing supported formats.

### Edge Cases

- **Large image upload (>5MB)**: System MUST reject uploads exceeding 5MB with a clear error message specifying the size limit. Microscope images are typically 1–3MB; 5MB provides headroom without allowing abuse.
- **Concurrent rapid uploads**: System MUST queue or reject concurrent uploads from the same session, returning a 429 status if rate-limited.
- **Missing/untrained ML model**: API MUST return HTTP 503 (Service Unavailable) with a JSON body: `{"error": "Model not loaded", "detail": "No trained model found. Run train.py first."}` if the model file is absent.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST accept standard microscope image formats (JPG, PNG, JPEG).
- **FR-002**: System MUST process the image through the base model and return a classification prediction.
- **FR-003**: System MUST map internal model logits to strict protocol labels (Wear Zone, Wear Type, Recommendation) defined by Alhadeff et al. 2019.
- **FR-004**: System MUST display the returned classification, probabilities, and mapped labels in a clear, accessible Result Card UI.
- **FR-005**: System MUST prevent submission of unsupported file types and display actionable error messages.
- **FR-006**: System MUST serve requests via local development ports (Vite on 5173, Express on 3000, FastAPI on 8000) for readiness validation.
- **FR-007**: System MUST reject image uploads exceeding 5MB with an actionable error message.
- **FR-008**: Ground truth labels (`labels.csv`) MUST be derived from a quantitative two-signal methodology: slot-count thresholds (primary) + image-based metrics such as edge gradient magnitude (secondary), NOT visual inspection alone.
- **FR-009**: Training and test datasets MUST be split at the original-image level BEFORE augmentation to prevent data leakage. Augmented copies of the same original image MUST NOT appear in both sets.
- **FR-010**: After model evaluation on the test set, the system MUST generate a confusion matrix and a classification report (precision, recall, F1-score, support per class).

### Key Entities

- **UploadFile**: The provided user image, validated for size and type.
- **PredictionResult**: The structured output containing `usable`, `confidence`, `probability_usable`, `probability_not_usable`, `wear_zone`, `wear_type`, and `recommendation`.

### Data Strategy

**Dataset**: 28 original microscope images (15 usable, 13 not usable) across 3 tools (T1, T2, T3).

**Split (at original-image level, BEFORE augmentation)**:
- **Training originals**: 11 usable + 10 not usable = 21 images
- **Test originals**: 4 usable + 3 not usable = 7 images

**Augmentation**: 40× multiplier applied SEPARATELY to each split:
- Training set: 21 × 40 = **840 images**
- Test set: 7 × 40 = **280 images**
- **Total**: 1,120 images

**Rationale**: Splitting originals before augmentation ensures zero data leakage. Augmented copies share the same visual "DNA" as their parent; if copies of the same original appear in both train and test, the model memorizes rather than generalizes.

### Classification Methodology

**Requirement**: All USABLE/NOT_USABLE labels MUST be backed by quantitative, reproducible criteria — not visual inspection.

**Two-signal approach**:
1. **Primary signal — Slot count threshold**: The slot count (number of machining passes) is the measured independent variable from the Alhadeff et al. 2019 wear curve. Zone transitions (I→II→III) are identified by inflection points in the wear-vs-slot-count curve (second derivative analysis). Zone III onset = NOT_USABLE.
2. **Secondary signal — Image-based metric**: A quantitative proxy computed from the image (e.g., Sobel/Canny edge gradient magnitude at the cutting edge, or texture entropy). This provides independent confirmation of wear progression without relying on subjective visual assessment.

**Justification**: Per Alhadeff et al. 2019 Section 3.7, face wear exceeding 0.2× tool diameter (0.1mm for a 0.5mm tool) constitutes catastrophic failure. The slot-count threshold captures when this occurs; the image metric provides a measurable supporting signal.

### Hardware Requirements (Full Stack)

**Training** (`python scripts/train.py`):
- **Model**: ResNet-18 — 11.7M parameters, ~44.7MB weights (FP32)
- **GPU memory estimate**: batch_size × image_size² × channels × 4 bytes × ~3 (activations + gradients) ≈ 2 × 224² × 3 × 4 × 3 ≈ **3.6MB per batch** (minimal; ResNet-18 fits comfortably on any modern GPU)
- **Minimum**: 4GB RAM, CPU-only (will be slow: ~15–30 min for 50 epochs)
- **Recommended**: 8GB RAM, any CUDA GPU with ≥2GB VRAM (training: ~3–5 min)

**Inference** (`uvicorn api.main:app`):
- **Minimum**: 2GB RAM, CPU-only (~50–200ms per image)
- Single image inference loads model once, processes one 224×224 image — negligible resource usage

**Full stack** (FastAPI + Express + React dev server simultaneously):
- **Minimum**: 4GB RAM total (FastAPI ~200MB, Express ~100MB, Vite ~150MB)
- **Recommended**: 8GB RAM for comfortable development with model loaded

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Core system flow from React UI -> Express Proxy -> FastAPI Backend -> ML Model -> Response successfully completes for 100% of valid test images.
- **SC-002**: End-to-end inference turnaround time is under 5 seconds per image.
- **SC-003**: 100% of uploaded unsupported files trigger graceful human-readable validation errors instead of system crashes.
- **SC-004**: Verification script `verify_labels.py` must run and successfully validate the integrity of `labels.csv`.
- **SC-005**: Model evaluation MUST produce a confusion matrix and classification report (precision, recall, F1-score per class) on the held-out test set.
- **SC-006**: No augmented copies of the same original image appear in both training and test sets (zero data leakage verified).
- **SC-007**: Every label in `labels.csv` MUST cite the quantitative basis for its classification (slot-count threshold and/or image metric value), not visual inspection alone.

## Clarifications

### Session 2026-04-04

- Q: What is the train/test split strategy to prevent data leakage? → A: Split 28 originals into 21 train (11U+10NU) and 7 test (4U+3NU) BEFORE augmentation. Apply 40× augmentation separately to each split.
- Q: What quantitative method should determine USABLE vs NOT_USABLE labels? → A: Two-signal approach — slot-count thresholds from the Alhadeff wear curve (primary) + image-based metrics like edge gradient magnitude (secondary).
- Q: What hardware requirements should be documented? → A: Full stack: training + inference + all three servers (FastAPI, Express, Vite) running simultaneously.
- Q: What evaluation output is needed after testing? → A: Confusion matrix + full classification report (precision, recall, F1-score, support per class).
- Q: What augmentation multiplier to use? → A: Keep 40× per original image.
