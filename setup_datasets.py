"""
setup_datasets.py
-----------------
This helper script automatically extracts both zip archives into the correct
directory structure expected by train.py and predict.py.

Run this ONCE before running train.py:
    python setup_datasets.py
"""

import os
import zipfile

# ─── Configuration ────────────────────────────────────────────────────────────
BASE_DIR          = os.path.dirname(os.path.abspath(__file__))
IMAGE_ZIP         = os.path.join(BASE_DIR, "archive.zip")          # Food images
NUTRITION_ZIP     = os.path.join(BASE_DIR, "archive (1).zip")      # Nutrition CSVs
IMAGE_DEST        = os.path.join(BASE_DIR, "dataset_images")       # Target for images
NUTRITION_DEST    = os.path.join(BASE_DIR, "dataset_nutrition")    # Target for CSVs
# ──────────────────────────────────────────────────────────────────────────────


def extract_zip(zip_path, dest_path, label):
    """Extracts a zip file to the destination folder with progress updates."""
    if not os.path.exists(zip_path):
        print(f"  [SKIP] '{os.path.basename(zip_path)}' not found — skipping {label}.")
        return False

    if os.path.exists(dest_path) and os.listdir(dest_path):
        print(f"  [OK]   '{dest_path}' already has contents — skipping {label}.")
        return True

    os.makedirs(dest_path, exist_ok=True)
    print(f"  Extracting {label} ...")
    print(f"    Source : {zip_path}")
    print(f"    Dest   : {dest_path}")

    with zipfile.ZipFile(zip_path, 'r') as zf:
        members = zf.infolist()
        total = len(members)
        for i, member in enumerate(members, 1):
            zf.extract(member, dest_path)
            # Print progress every 500 files
            if i % 500 == 0 or i == total:
                print(f"    {i}/{total} files extracted...", end='\r')

    print(f"\n  [DONE] {label} extracted successfully.\n")
    return True


def verify_structure():
    """Checks that the extracted structure looks as expected."""
    print("─── Verification ───────────────────────────────────────────────────")

    # Image dataset: expect at least one sub-folder (food class folder)
    image_classes = []
    for root, dirs, files in os.walk(IMAGE_DEST):
        image_classes.extend(dirs)
        break  # Only top-level

    if image_classes:
        print(f"  [OK]  Image dataset — {len(image_classes)} top-level class folders found.")
        print(f"        Sample classes: {image_classes[:5]}")
    else:
        print(f"  [WARN] No class folders found under '{IMAGE_DEST}'.")
        print(f"         Check 'dataset_setup_guide.md' to manually set DATASET_DIR in train.py.")

    # Nutrition dataset: expect at least one CSV
    csv_files = []
    for root, dirs, files in os.walk(NUTRITION_DEST):
        csv_files.extend([f for f in files if f.endswith('.csv')])

    if csv_files:
        print(f"  [OK]  Nutrition dataset — {len(csv_files)} CSV files found.")
        print(f"        Files: {csv_files}")
    else:
        print(f"  [WARN] No CSV files found under '{NUTRITION_DEST}'.")

    print("────────────────────────────────────────────────────────────────────\n")


def main():
    print("=" * 68)
    print("  PrepIt — Food Recognition Dataset Setup")
    print("=" * 68)
    print()

    print("Step 1 — Extracting food image dataset (this may take a while)...")
    extract_zip(IMAGE_ZIP, IMAGE_DEST, "Food Images (archive.zip)")

    print("Step 2 — Extracting nutrition CSV dataset...")
    extract_zip(NUTRITION_ZIP, NUTRITION_DEST, "Nutrition CSVs (archive (1).zip)")

    print("Step 3 — Verifying directory structure...")
    verify_structure()

    print("Setup complete!")
    print()
    print("NEXT STEPS:")
    print("  1. Open train.py and confirm DATASET_DIR points to the correct folder.")
    print("     Current value: 'dataset_images/Food Classification dataset'")
    print("  2. Run:  python train.py")
    print("  3. After training, run:  python app.py")
    print()


if __name__ == "__main__":
    main()
