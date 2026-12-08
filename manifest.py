import os
import pandas as pd
from preprocessing import check_image_quality, get_file_hash

RAW_DIR = "data/raw"
MANIFEST_PATH = "data/manifest.csv"

# Mapping folder names to formal class labels
CLASS_MAP = {
    "Healthy": "Healthy_Green",
    "Yellow": "Yellow_Leaf",
    "Brown": "Brown_Or_Damaged"
}

def build_manifest():
    records = []
    seen_hashes = set()

    if not os.path.exists(RAW_DIR):
        print(f"Folder '{RAW_DIR}' not found. Please create Healthy, Yellow, Brown folders inside it.")
        return

    for folder_name, label_name in CLASS_MAP.items():
        folder_path = os.path.join(RAW_DIR, folder_name)
        if not os.path.exists(folder_path):
            continue

        for fname in sorted(os.listdir(folder_path)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            fpath = os.path.join(folder_path, fname)

            # Extract metadata from filename (e.g., plant1_healthy_day_01.jpg)
            parts = os.path.splitext(fname)[0].split("_")
            plant_group = parts[0] if len(parts) > 0 else "plant_unknown"
            light_group = parts[2] if len(parts) > 2 else "standard_light"

            # Check duplicates and quality (FR-01)
            img_hash = get_file_hash(fpath)
            is_duplicate = img_hash in seen_hashes
            seen_hashes.add(img_hash)

            is_valid, blur_val, bright_val, status_msg = check_image_quality(fpath)

            records.append({
                "image_id": fname,
                "filepath": fpath.replace("\\", "/"),
                "plant_species": "Citrus_limon",
                "label": label_name,
                "capture_device": "Smartphone_Camera",
                "location_group": plant_group,
                "lighting_group": light_group,
                "annotator": "Hemasri_C",
                "license": "Original_Consented_Self",
                "is_duplicate": is_duplicate,
                "blur_score": round(blur_val, 2),
                "brightness": round(bright_val, 2),
                "quality_status": "Valid" if (is_valid and not is_duplicate) else f"Flagged: {status_msg}"
            })

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    df.to_csv(MANIFEST_PATH, index=False)
    print(f"Manifest saved to {MANIFEST_PATH} with {len(df)} images.")

if __name__ == "__main__":
    build_manifest()