from pathlib import Path
import pandas as pd

# Tento skript som použila na vytvorenie samostatnej 100-obrázkovej množiny pre piaty pilotný beh.


BASE_DIR = Path(__file__).resolve().parent.parent
LABELS_DIR = BASE_DIR / "labels"

INPUT_PATH = LABELS_DIR / "train_labels_remaining_after_pilots.csv"
OUTPUT_PATH = LABELS_DIR / "pilot5_labels.csv"


RANDOM_SEED = 123
# Pre piaty pilot chcem vyváženú množinu 100 obrázkov, teda 25 z každej triedy.
PILOT5_COUNTS = {
    "round_smooth": 25,
    "inbetween_smooth": 25,
    "edge_on": 25,
    "spiral": 25,
}


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Neexistuje súbor: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    print("Načítaný súbor:", INPUT_PATH)
    print("Celkový počet riadkov:", len(df))
    print("\nPočty tried v zostávajúcom train:")
    print(df["label"].value_counts())

    sampled_parts = []

    # Z každej triedy vyberiem požadovaný počet obrázkov.
    for label, count in PILOT5_COUNTS.items():
        class_df = df[df["label"] == label]

        if len(class_df) < count:
            raise ValueError(
                f"Nedostatok obrázkov pre triedu '{label}'. "
                f"Požadované: {count}, dostupné: {len(class_df)}"
            )

        sampled_class = class_df.sample(n=count, random_state=RANDOM_SEED)
        sampled_parts.append(sampled_class)

    pilot5_df = pd.concat(sampled_parts, axis=0)
    pilot5_df = pilot5_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    pilot5_df["pilot_set"] = "pilot5"

    pilot5_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print("\nPILOT5:")
    print("Počet obrázkov:", len(pilot5_df))
    print("Počty tried:")
    print(pilot5_df["label"].value_counts())
    print("Uložené do:", OUTPUT_PATH)


if __name__ == "__main__":
    main()