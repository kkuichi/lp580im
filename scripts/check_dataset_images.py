from pathlib import Path
from collections import Counter
from PIL import Image

# Tento skript som použila na technickú kontrolu obrázkov po rozdelení datasetu na train, validation a test.

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data_processed" / "split_dataset"

SPLITS = ["train", "val", "test"]

# Pomocné premenné zbierajú počty obrázkov, módy, rozmery a prípadné poškodené súbory.
total_images = 0
broken_images = []
image_modes = Counter()
image_sizes = Counter()
split_class_counts = {}


# KONTROLA
# Postupne prejdem train, validation aj test priečinok.
for split in SPLITS:
    split_path = DATA_DIR / split

    if not split_path.exists():
        raise FileNotFoundError(f"Chýba priečinok: {split_path}")

    split_class_counts[split] = {}

    # V každom splite prejdem jednotlivé triedy uložené ako podpriečinky.
    for class_dir in sorted(split_path.iterdir()):
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name
        image_files = list(class_dir.glob("*.jpg"))
        split_class_counts[split][class_name] = len(image_files)

        for image_path in image_files:
            total_images += 1
            try:
                # Obrázok najprv overím a potom z neho načítam technické vlastnosti.
                with Image.open(image_path) as img:
                    img.verify()

                with Image.open(image_path) as img:
                    image_modes[img.mode] += 1
                    image_sizes[img.size] += 1

            except Exception:
                broken_images.append(str(image_path))


# VÝPIS -------------------------------------------------

print("Celkový počet obrázkov:", total_images)

print("\nPočty obrázkov podľa splitov a tried:")
for split, counts in split_class_counts.items():
    print(f"\n{split.upper()}:")
    for class_name, count in counts.items():
        print(f"  {class_name}: {count}")

print("\nPočty podľa farebného módu:")
for mode, count in image_modes.items():
    print(f"  {mode}: {count}")

print("\nNajčastejšie rozmery obrázkov:")
for size, count in image_sizes.most_common(10):
    print(f"  {size}: {count}")

print("\nPočet poškodených obrázkov:", len(broken_images))
if broken_images:
    print("Prvých 10 poškodených obrázkov:")
    for path in broken_images[:10]:
        print(path)