from pathlib import Path
import shutil
import pandas as pd
from tqdm import tqdm

# Tento skript som použila na skopírovanie obrázkov pre prvé štyri pilotné množiny do samostatných priečinkov.

BASE_DIR = Path(__file__).resolve().parent.parent
LABELS_DIR = BASE_DIR / "labels"
TRAIN_IMAGES_DIR = BASE_DIR / "data_processed" / "split_dataset" / "train"
PILOT_OUTPUT_DIR = BASE_DIR / "data_processed" / "pilot_dataset"

PILOT_FILES = [
    "pilot1_labels.csv",
    "pilot2_labels.csv",
    "pilot3_labels.csv",
    "pilot4_labels.csv",
]

# Funkcia pre jeden pilotný CSV súbor nájde príslušné obrázky v train množine a skopíruje ich do pilotného priečinka.
def copy_images_for_pilot(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Neexistuje súbor: {csv_path}")

    df = pd.read_csv(csv_path)

    pilot_name = csv_path.stem.replace("_labels", "")
    pilot_dir = PILOT_OUTPUT_DIR / pilot_name

    copied = 0
    missing = 0

    print(f"\nSpracovávam {pilot_name}...")

    # Každý obrázok hľadám v train priečinku podľa jeho skutočnej triedy.
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Kopírujem {pilot_name}"):
        image_name = row["image_name"]
        label = row["label"]

        src_path = TRAIN_IMAGES_DIR / label / image_name
        dst_dir = pilot_dir / label
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_path = dst_dir / image_name

        if src_path.exists():
            shutil.copy2(src_path, dst_path)
            copied += 1
        else:
            print(f"Chýba obrázok: {src_path}")
            missing += 1

    print({pilot_name.upper()})
    print(f"Skopírované: {copied}")
    print(f"Chýbajúce: {missing}")
    print(f"Výstupný priečinok: {pilot_dir}")


def main():
    PILOT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Zdrojový priečinok TRAIN obrázkov:")
    print(TRAIN_IMAGES_DIR)
    print("\nCieľový priečinok PILOT obrázkov:")
    print(PILOT_OUTPUT_DIR)

    for pilot_file in PILOT_FILES:
        csv_path = LABELS_DIR / pilot_file
        copy_images_for_pilot(csv_path)

    print("\nVšetko hotovo.")


if __name__ == "__main__":
    main()