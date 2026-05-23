import pandas as pd
from pathlib import Path
import sys

def verify_labels():
    labels_csv = Path("e:/MicroMillingPhase2/data/labels.csv")
    if not labels_csv.exists():
        print(f"Error: {labels_csv} not found")
        sys.exit(1)

    df = pd.read_csv(labels_csv)
    
    # 1. Verify required columns
    required_cols = ["image_path", "usable", "wear_zone", "wear_type", 
                     "confidence", "notes", "slot_count", "vb_micrometers", 
                     "scale_um_per_px", "classification_basis"]
    for col in required_cols:
        if col not in df.columns:
            print(f"Error: Missing column '{col}'")
            sys.exit(1)

    # 2. Verify no nulls in required columns
    if df.isnull().any().any():
        print("Error: Found null values in labels.csv")
        print(df.isnull().sum())
        sys.exit(1)

    # 3. Verify labels align with threshold
    # If VB >= 50.0 (with a tiny float tolerance), usable must be 0
    for _, row in df.iterrows():
        # Due to float rounding in string print, checking logically:
        if row['vb_micrometers'] >= 49.95:
            if row['usable'] != 0:
                print(f"Error: {row['image_path']} has VB={row['vb_micrometers']} but is marked Usable")
                sys.exit(1)
        else:
            if row['usable'] != 1:
                print(f"Error: {row['image_path']} has VB={row['vb_micrometers']} but is marked Not Usable")
                sys.exit(1)

    print("All checks passed. labels.csv is valid and math-backed.")

if __name__ == "__main__":
    verify_labels()
