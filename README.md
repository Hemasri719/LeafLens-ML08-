# LeafLens — Citrus Leaf Health & Quality Analyzer

**LeafLens** is an end-to-end computer vision prototype for classifying *Citrus limon* (lemon) leaf health under varying indoor and outdoor lighting conditions. A key design goal of the system is reliability under imperfect real-world captures: before invoking deep learning inference, the application evaluates image quality (sharpness and brightness) and abstains when image quality or prediction confidence falls below safe thresholds.

---

## 1. Problem Statement & Target Classes

Real-world leaf photographs taken in gardens, fields, or indoor settings frequently suffer from motion blur, out-of-focus capture, low illumination, or uneven shadows. Feeding low-quality images directly into a classifier can produce overconfident yet unreliable predictions.

**LeafLens** addresses this by pairing an automated image quality gate and confidence threshold with a three-class *Citrus limon* leaf classifier:

- **`Healthy_Green`**: Leaves exhibiting normal green coloration with no prominent yellowing or tissue damage.
- **`Yellow_Leaf`**: Leaves showing yellowing or chlorosis-like color shifts.
- **`Brown_Or_Damaged`**: Leaves showing browning, spotting, drying, or physical/lesion damage.

---

## 2. System Architecture & Workflow

The pipeline operates in four sequential stages:

1. **Dataset Indexing & Split Management (`src/manifest.py`, `src/split.py`)**
   - Catalogs raw *Citrus limon* leaf images from `data/raw/` into `data/manifest.csv`.
   - Creates structured train/validation/test splits in `data/splits.csv` using group-aware separation (`location_group` where applicable) to prevent data leakage across related captures.

2. **Image Quality Gate & Preprocessing (`src/preprocessing.py`)**
   - Evaluates input images using OpenCV-based **sharpness (blur score)** and **brightness (mean luminance)** checks.
   - Blocks or flags blurry or overly dark images (`is_valid = False`) with an explicit abstaining warning rather than forcing a guess.
   - Resizes valid images and applies consistent normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) matching training (`NFR-02`).

3. **Model Training & Evaluation (`src/baseline.py`, `src/train_cnn.py`, `src/evaluate.py`)**
   - Trains a **Baseline Random Forest** model (`models/baseline_rf.pkl`) as a reference benchmark.
   - Fine-tunes a **MobileNetV2** convolutional neural network (`models/mobilenet_leaflens.pth`) for three-class *Citrus limon* leaf classification.
   - Evaluates models and exports `reports/results_table.csv` alongside `reports/figures/confusion_matrix.png`.

4. **Interactive Landing Dashboard & Acceptance Testing (`app/dashboard.py`, `src/acceptance_tests.py`)**
   - Provides a Streamlit web landing dashboard (`app/dashboard.py`) featuring quality gate cards, abstaining warnings, top-class prediction with confidence threshold (`0.60`), three-class probability breakdown, and model evaluation summary.
   - Runs automated checks via `src/acceptance_tests.py` and logs results to `evidence/acceptance_test.log`.

---

## 3. Repository Structure

```text
LEAFLENS/
├── app/
│   └── dashboard.py                  # Streamlit landing dashboard for LeafLens
├── data/
│   ├── raw/                          # Raw Citrus limon leaf images organized by class
│   ├── manifest.csv                  # Dataset manifest with file paths, labels, and groups
│   └── splits.csv                    # Train / validation / test split assignments
├── docs/
│   ├── T1_definition.md              # Project scope, functional & non-functional requirements
│   └── experiement_logs.md           # Training runs, observations, and tuning notes
├── evidence/
│   ├── acceptance_test.log           # Output log from automated acceptance tests
│   └── screenshots/                  # Dashboard & test verification screenshots
├── models/
│   ├── baseline_rf.pkl               # Saved baseline Random Forest model
│   └── mobilenet_leaflens.pth        # Trained MobileNetV2 model checkpoint
├── reports/
│   ├── figures/
│   │   └── confusion_matrix.png      # Confusion matrix visualization
│   ├── results_table.csv             # Evaluation metrics comparison table
│   └── final_report.pdf              # Final project report
├── src/
│   ├── manifest.py                   # Builds data/manifest.csv from raw images
│   ├── split.py                      # Generates non-overlapping data/splits.csv
│   ├── preprocessing.py              # Image quality gate & resize/tensor utilities
│   ├── baseline.py                   # Trains baseline_rf.pkl
│   ├── train_cnn.py                  # Trains mobilenet_leaflens.pth
│   ├── evaluate.py                   # Computes metrics, CSV table & confusion matrix
│   └── acceptance_tests.py           # Runs acceptance test suite & writes log
├── requirements.txt                  # Python package dependencies
└── README.md                         # Project documentation
