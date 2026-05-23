import pandas as pd
import json
from pathlib import Path
from sklearn.model_selection import train_test_split

def generate_split_manifest():
    labels_csv = Path("e:/MicroMillingPhase2/data/labels.csv")
    out_json = Path("e:/MicroMillingPhase2/data/split_manifest.json")
    
    df = pd.read_csv(labels_csv)
    
    # We want ~7 test images, so ~25% of 28 is 7.
    train_idx, test_idx = train_test_split(
        df.index, 
        test_size=0.25, 
        stratify=df['usable'], 
        random_state=42
    )
    
    train_paths = df.loc[train_idx, 'image_path'].tolist()
    test_paths = df.loc[test_idx, 'image_path'].tolist()
    
    manifest = {
        "train": train_paths,
        "test": test_paths
    }
    
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4)
        
    print(f"Generated {out_json}")
    print(f"Train split: {len(train_paths)} images")
    print(f"Test split: {len(test_paths)} images")
    
if __name__ == "__main__":
    generate_split_manifest()
