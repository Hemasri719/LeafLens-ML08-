import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from preprocessing import load_and_resize

SPLITS_PATH = "data/splits.csv"
MODEL_PATH = "models/baseline_rf.pkl"

def extract_color_histogram(img_path, bins=16):
    """Extracts normalized RGB color histogram features for the simple baseline."""
    img = load_and_resize(img_path)
    arr = np.array(img)
    
    features = []
    for channel in range(3):
        hist, _ = np.histogram(arr[:, :, channel], bins=bins, range=(0, 256))
        hist = hist.astype("float") / (hist.sum() + 1e-7)
        features.extend(hist)
    return np.array(features)

def train_baseline():
    if not os.path.exists(SPLITS_PATH):
        print(f"Splits file not found at {SPLITS_PATH}. Run split.py first.")
        return

    df = pd.read_csv(SPLITS_PATH)
    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]

    X_train = np.array([extract_color_histogram(p) for p in train_df["filepath"]])
    y_train = train_df["label"].values

    X_test = np.array([extract_color_histogram(p) for p in test_df["filepath"]])
    y_test = test_df["label"].values

    # Simple Random Forest baseline
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    print(f"Baseline model saved to {MODEL_PATH}")

    if len(X_test) > 0:
        preds = clf.predict(X_test)
        print("\n--- Baseline Test Report ---")
        print(classification_report(y_test, preds, zero_division=0))

if __name__ == "__main__":
    train_baseline()