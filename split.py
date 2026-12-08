import os
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

MANIFEST_PATH = "data/manifest.csv"
SPLITS_PATH = "data/splits.csv"

def create_splits():
    if not os.path.exists(MANIFEST_PATH):
        print(f"Manifest not found at {MANIFEST_PATH}. Run manifest.py first.")
        return

    df = pd.read_csv(MANIFEST_PATH)
    
    # Filter out duplicates and low-quality images before splitting
    clean_df = df[(df["is_duplicate"] == False) & (df["quality_status"] == "Valid")].copy()
    
    if len(clean_df) < 5:
        print("Not enough valid images to split yet. Add photos and re-run.")
        return

    # Plant-level group split so same plant never appears in both train and test (FR-03 & AT-01)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(gss.split(clean_df, clean_df["label"], groups=clean_df["location_group"]))

    clean_df["split"] = "train"
    clean_df.iloc[test_idx, clean_df.columns.get_loc("split")] = "test"

    # Also mark held-out lighting condition for domain-shift evaluation (FR-03)
    unique_lights = clean_df["lighting_group"].unique()
    shift_light = unique_lights[-1] if len(unique_lights) > 1 else "night"
    clean_df["is_lighting_holdout"] = clean_df["lighting_group"] == shift_light

    clean_df.to_csv(SPLITS_PATH, index=False)
    print(f"Saved {len(clean_df)} records to {SPLITS_PATH}")
    print(clean_df["split"].value_counts())

if __name__ == "__main__":
    create_splits()