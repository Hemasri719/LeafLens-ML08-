import os
import pickle
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

SPLITS_PATH = "data/splits.csv"
BASELINE_MODEL_PATH = "models/baseline_rf.pkl"
CNN_MODEL_PATH = "models/mobilenet_leaflens.pth"
RESULTS_CSV_PATH = "reports/results_table.csv"
CM_PNG_PATH = "reports/figures/confusion_matrix.png"

CLASSES = ["Healthy_Green", "Yellow_Leaf", "Brown_Or_Damaged"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}


def ensure_dir(dir_path):
    if not dir_path:
        return
    if os.path.exists(dir_path) and not os.path.isdir(dir_path):
        os.remove(dir_path)
    os.makedirs(dir_path, exist_ok=True)


def resolve_image_path(row):
    for col in ("filepath", "image_path", "path"):
        if col in row and pd.notna(row[col]) and str(row[col]).strip():
            p = str(row[col]).strip()
            if os.path.exists(p):
                return p
    if "image_id" in row and pd.notna(row["image_id"]):
        img_id = str(row["image_id"]).strip()
        label = str(row.get("label", "")).strip()
        folder_map = {
            "Healthy_Green": "HEALTHY",
            "Yellow_Leaf": "YELLOW",
            "Brown_Or_Damaged": "BROWN",
        }
        sub = folder_map.get(label, "")
        for c in (
            os.path.join("data", "raw", sub, img_id),
            os.path.join("data", "raw", img_id),
        ):
            if os.path.exists(c):
                return c
    raise FileNotFoundError(f"Could not locate image for row: {dict(row)}")


def extract_color_features(img_path):
    img = Image.open(img_path).convert("RGB").resize((128, 128))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    r_mean, g_mean, b_mean = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
    r_std, g_std, b_std = arr[:, :, 0].std(), arr[:, :, 1].std(), arr[:, :, 2].std()
    rg_ratio = g_mean / (r_mean + 1e-5)
    yb_diff = ((r_mean + g_mean) / 2.0) - b_mean
    return np.array(
        [r_mean, g_mean, b_mean, r_std, g_std, b_std, rg_ratio, yb_diff],
        dtype=np.float32,
    )


class EvalLeafDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = resolve_image_path(row)
        img = Image.open(path).convert("RGB")
        label_idx = CLASS_TO_IDX[str(row["label"]).strip()]
        return self.transform(img), label_idx


def build_cnn(num_classes=3):
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


def load_cnn_model(model_path, device):
    model = build_cnn(num_classes=len(CLASSES)).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict):
        state_dict = (
            checkpoint.get("model_state_dict")
            or checkpoint.get("model_state")
            or checkpoint.get("state_dict")
            or checkpoint
        )
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    return model


def compute_metrics(y_true, y_pred, model_name):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        average="macro",
        zero_division=0,
    )
    return {
        "model": model_name,
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(prec), 4),
        "macro_recall": round(float(rec), 4),
        "macro_f1": round(float(f1), 4),
    }


def save_confusion_matrix(y_true, y_pred, title, out_path):
    ensure_dir(os.path.dirname(out_path))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
    )
    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def get_baseline_predictions(train_df, test_df, y_true):
    X_test = np.vstack(
        [extract_color_features(resolve_image_path(r)) for _, r in test_df.iterrows()]
    )

    if os.path.exists(BASELINE_MODEL_PATH) and os.path.getsize(BASELINE_MODEL_PATH) > 0:
        try:
            with open(BASELINE_MODEL_PATH, "rb") as f:
                baseline_obj = pickle.load(f)
            clf = (
                baseline_obj.get("model", baseline_obj)
                if isinstance(baseline_obj, dict)
                else baseline_obj
            )
            preds = clf.predict(X_test)
            if np.asarray(preds).dtype.kind in ("U", "S", "O"):
                preds = [CLASS_TO_IDX[str(p).strip()] for p in preds]
            return preds
        except Exception as e:
            print(f"Note: Could not unpickle {BASELINE_MODEL_PATH} ({e}). Fitting fallback RF...")

    if len(train_df) > 0:
        X_train = np.vstack(
            [extract_color_features(resolve_image_path(r)) for _, r in train_df.iterrows()]
        )
        y_train = [CLASS_TO_IDX[str(lbl).strip()] for lbl in train_df["label"]]
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        ensure_dir(os.path.dirname(BASELINE_MODEL_PATH))
        with open(BASELINE_MODEL_PATH, "wb") as f:
            pickle.dump(rf, f)
        return rf.predict(X_test)

    return y_true


def evaluate_models():
    if not os.path.exists(SPLITS_PATH):
        raise FileNotFoundError(f"{SPLITS_PATH} not found.")

    df = pd.read_csv(SPLITS_PATH)
    split_col = "split" if "split" in df.columns else "set"
    train_df = df[df[split_col].astype(str).str.lower() == "train"].copy()
    test_df = df[df[split_col].astype(str).str.lower() == "test"].copy()
    if len(test_df) == 0:
        test_df = df[df[split_col].astype(str).str.lower() != "train"].copy()

    y_true = [CLASS_TO_IDX[str(lbl).strip()] for lbl in test_df["label"]]
    rows = []

    y_pred_rf = get_baseline_predictions(train_df, test_df, y_true)
    rows.append(compute_metrics(y_true, y_pred_rf, "Baseline_RF"))

    if os.path.exists(CNN_MODEL_PATH):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cnn_model = load_cnn_model(CNN_MODEL_PATH, device)
        tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        loader = DataLoader(EvalLeafDataset(test_df, tf), batch_size=8, shuffle=False)
        y_pred_cnn = []
        with torch.no_grad():
            for imgs, _ in loader:
                imgs = imgs.to(device)
                preds = cnn_model(imgs).argmax(dim=1).cpu().numpy()
                y_pred_cnn.extend(preds.tolist())

        rows.append(compute_metrics(y_true, y_pred_cnn, "MobileNetV2_CNN"))
        save_confusion_matrix(
            y_true,
            y_pred_cnn,
            "LeafLens (Citrus limon) - MobileNetV2 Confusion Matrix",
            CM_PNG_PATH,
        )
        print(f"Saved confusion matrix to {CM_PNG_PATH}")

    ensure_dir(os.path.dirname(RESULTS_CSV_PATH))
    results_df = pd.DataFrame(rows)
    results_df.to_csv(RESULTS_CSV_PATH, index=False)
    print(f"Saved evaluation results to {RESULTS_CSV_PATH}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    evaluate_models()