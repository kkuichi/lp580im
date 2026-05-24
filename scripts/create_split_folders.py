from pathlib import Path
import shutil
import pandas as pd
from tqdm import tqdm

# Tento skript som použila na vytvorenie priečinkovej štruktúry datasetu podľa splitov a tried pre ImageFolder.

BASE_DIR = Path(__file__).resolve().parent.parent

SOURCE_DIR = BASE_DIR / "data_processed" / "selected_images"

TRAIN_CSV = BASE_DIR / "labels" / "train_labels.csv"
VAL_CSV = BASE_DIR / "labels" / "val_labels.csv"
TEST_CSV = BASE_DIR / "labels" / "test_labels.csv"

TARGET_BASE_DIR = BASE_DIR / "data_processed" / "split_dataset"

# Funkcia skopíruje obrázky z jedného CSV súboru do príslušného splitu a triedy.
def copy_images_from_csv(csv_path, split_name):
    df = pd.read_csv(csv_path)

    copied = 0
    missing = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Kopírujem {split_name}"):
        image_name = row["image_name"]
        label = row["label"]

        src = SOURCE_DIR / image_name
        dst_dir = TARGET_BASE_DIR / split_name / label
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / image_name

        if src.exists():
            shutil.copy2(src, dst)
            copied += 1
        else:
            missing += 1

    print(f"\n{split_name.upper()} hotovo.")
    print(f"Skopírované: {copied}")
    print(f"Chýbajúce: {missing}")



# KONTROLA
if not SOURCE_DIR.exists():
    raise FileNotFoundError(f"Chýba zdrojový priečinok: {SOURCE_DIR}")

for path in [TRAIN_CSV, VAL_CSV, TEST_CSV]:
    if not path.exists():
        raise FileNotFoundError(f"Chýba CSV súbor: {path}")


# VÝSTUP -------------------------------------------------

copy_images_from_csv(TRAIN_CSV, "train")
copy_images_from_csv(VAL_CSV, "val")
copy_images_from_csv(TEST_CSV, "test")


print("Výstupný priečinok:", TARGET_BASE_DIR)