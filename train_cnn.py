import os
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

SPLITS_PATH = "data/splits.csv"
MODEL_SAVE_PATH = "models/mobilenet_leaflens.pth"

CLASSES = ["Healthy_Green", "Yellow_Leaf", "Brown_Or_Damaged"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASSES)}

BATCH_SIZE = 8
EPOCHS = 12
LEARNING_RATE = 1e-3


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
        candidates = [
            os.path.join("data", "raw", sub, img_id),
            os.path.join("data", "raw", img_id),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
    raise FileNotFoundError(f"Could not locate image for row: {dict(row)}")


class LemonLeafDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = resolve_image_path(row)
        img = Image.open(img_path).convert("RGB")

        raw_label = str(row["label"]).strip()
        if raw_label not in CLASS_TO_IDX:
            raise KeyError(
                f"Unknown label '{raw_label}'. Expected one of {list(CLASS_TO_IDX.keys())}"
            )
        label_idx = CLASS_TO_IDX[raw_label]

        if self.transform is not None:
            img = self.transform(img)

        return img, label_idx


def build_model(num_classes=3):
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


def train_model():
    if not os.path.exists(SPLITS_PATH):
        raise FileNotFoundError(f"{SPLITS_PATH} not found. Run 'py src/split.py' first.")

    df = pd.read_csv(SPLITS_PATH)
    split_col = "split" if "split" in df.columns else "set"
    train_df = df[df[split_col].astype(str).str.lower() == "train"].copy()
    val_df = df[df[split_col].astype(str).str.lower() != "train"].copy()

    if len(train_df) == 0:
        raise ValueError("No training rows found in data/splits.csv.")

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = LemonLeafDataset(train_df, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    val_loader = None
    if len(val_df) > 0:
        val_dataset = LemonLeafDataset(val_df, transform=eval_transform)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training MobileNetV2 on {device}...")

    model = build_model(num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        msg = f"Epoch [{epoch}/{EPOCHS}] - Loss: {train_loss:.4f} - Train Acc: {train_acc:.2f}"

        if val_loader is not None:
            model.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    outputs = model(imgs)
                    preds = outputs.argmax(dim=1)
                    val_correct += (preds == labels).sum().item()
                    val_total += labels.size(0)
            val_acc = val_correct / max(val_total, 1)
            msg += f" - Val Acc: {val_acc:.2f}"

        print(msg)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": CLASSES,
            "class_to_idx": CLASS_TO_IDX,
            "idx_to_class": IDX_TO_CLASS,
        },
        MODEL_SAVE_PATH,
    )
    print(f"Saved trained CNN model to {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train_model()