from pathlib import Path
import shutil
import pandas as pd
from tqdm import tqdm

# Tento skript som použila na výber a skopírovanie obrázkov, ktoré patria do finálneho 4-triedneho datasetu.

BASE_DIR = Path(__file__).resolve().parent.parent

LABELS_CSV = BASE_DIR / "labels" / "final_4class_labels.csv"
SOURCE_DIR = BASE_DIR / "data_raw" / "images_training_rev1"
TARGET_DIR = BASE_DIR / "data_processed" / "selected_images"

TARGET_DIR.mkdir(parents=True, exist_ok=True)


# KONTROLA
if not LABELS_CSV.exists():
    raise FileNotFoundError(f"Nenašiel sa CSV súbor: {LABELS_CSV}")

if not SOURCE_DIR.exists():
    raise FileNotFoundError(f"Nenašiel sa priečinok s obrázkami: {SOURCE_DIR}")

# Načítam tabuľku do pandas DataFrame, aby sa s ňou dalo ďalej filtrovať a vyhodnocovať.
df = pd.read_csv(LABELS_CSV)

if "image_name" not in df.columns:
    raise ValueError("V CSV chýba stĺpec 'image_name'.")


copied = 0
missing = 0
missing_files = []

# Prejdem všetky obrázky uvedené vo finálnom CSV súbore a skopírujem ich zo zdrojového datasetu.
for image_name in tqdm(df["image_name"], desc="Kopírujem obrázky"):
    src = SOURCE_DIR / image_name
    dst = TARGET_DIR / image_name

    if src.exists():
        shutil.copy2(src, dst)
        copied += 1
    else:
        missing += 1
        missing_files.append(image_name)


# VÝSTUP -------------------------------------------------

print("Skopírované obrázky:", copied)
print("Chýbajúce obrázky:", missing)
print("Cieľový priečinok:", TARGET_DIR)

if missing_files:
    print("\nPrvých 10 chýbajúcich obrázkov:")
    for name in missing_files[:10]:
        print(name)