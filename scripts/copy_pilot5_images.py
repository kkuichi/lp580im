from pathlib import Path
import shutil
import pandas as pd
from tqdm import tqdm

# Tento skript som použila na skopírovanie obrázkov pre piaty pilotný beh do samostatného pilotného priečinka.

BASE_DIR = Path(__file__).resolve().parent.parent
LABELS_PATH = BASE_DIR / "labels" / "pilot5_labels.csv"
TRAIN_IMAGES_DIR = BASE_DIR / "data_processed" / "split_dataset" / "train"
PILOT_OUTPUT_DIR = BASE_DIR / "data_processed" / "pilot_dataset" / "pilot5"


def main():
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Neexistuje súbor: {LABELS_PATH}")


    df = pd.read_csv(LABELS_PATH)
    PILOT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Počítadlá slúžia na kontrolu, či sa všetky obrázky pre pilot 5 našli a skopírovali.
    copied = 0
    missing = 0

    print("Zdrojový priečinok TRAIN obrázkov:")
    print(TRAIN_IMAGES_DIR)
    print("\nCieľový priečinok PILOT5 obrázkov:")
    print(PILOT_OUTPUT_DIR)

    # Pre každý riadok z pilot5_labels.csv skopírujem obrázok do cieľovej triedy.
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Kopírujem pilot5"):
        image_name = row["image_name"]
        label = row["label"]

        src_path = TRAIN_IMAGES_DIR / label / image_name
        dst_dir = PILOT_OUTPUT_DIR / label
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_path = dst_dir / image_name

        if src_path.exists():
            shutil.copy2(src_path, dst_path)
            copied += 1
        else:
            print(f"Chýba obrázok: {src_path}")
            missing += 1

    print(f"Skopírované: {copied}")
    print(f"Chýbajúce: {missing}")
    print(f"Výstupný priečinok: {PILOT_OUTPUT_DIR}")


if __name__ == "__main__":
    main()