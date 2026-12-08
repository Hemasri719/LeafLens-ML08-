# Task T1: Problem Definition & Scope (ML-08: LeafLens)

## 1. Use-Case & Decision User
- **Project:** LeafLens Under Changing Light — Lemon Leaf (*Citrus limon*)
- **Target User:** Home gardeners and students testing leaf classification across lighting conditions.
- **Objective:** Classify lemon leaf visual condition across varying household lighting setups and provide confidence-calibrated outputs with quality abstention.

## 2. Target & Output Definition
The model classifies input lemon leaf images into 3 visual categories:
1. `Healthy_Green`: Normal green lemon leaf without major discoloration or damage.
2. `Yellow_Leaf`: Leaves showing yellowing or pale yellow patches.
3. `Brown_Or_Damaged`: Leaves with brown tips, spots, dry areas, or physical damage.

**System Output:** Predicted class label, confidence score (%), and image quality status (blur/brightness check).

## 3. Scope & Exclusions
- **In-Scope:** Lemon leaf (*Citrus limon*) images taken in `.jpg`/`.png` format under indoor/outdoor lighting; abstaining on blurry or overly dim images.
- **Out-of-Scope (Exclusions):** Non-lemon species outside the dataset scope and definitive agricultural or plant pathology diagnosis.

## 4. Requirement Traceability Matrix
| Req ID | Description | Implementation Module |
| :--- | :--- | :--- |
| FR-01 | Image manifest, blur & duplicate check | `src/manifest.py`, `src/preprocessing.py` |
| FR-02 | Baseline model & Transfer learning model | `src/baseline.py`, `src/train_cnn.py` |
| FR-03 | Plant-level group split & lighting shift test | `src/split.py`, `src/evaluate.py` |
| FR-04 | Per-class recall, confusion matrix & abstention | `src/evaluate.py`, `app/dashboard.py` |
| FR-05 | Image upload UI with quality warning & scope notice | `app/dashboard.py` |