from pathlib import Path
import pandas as pd

# Tento skript som použila na vytvorenie pilotných množín pre postupné ladenie promptu bez použitia testovacích dát.

BASE_DIR = Path(__file__).resolve().parent.parent
LABELS_DIR = BASE_DIR / "labels"

TRAIN_LABELS_PATH = LABELS_DIR / "train_labels.csv"


RANDOM_SEED = 42

# Pilot 1: 5 obrázkov
PILOT1_COUNTS = {
    "round_smooth": 1,
    "inbetween_smooth": 1,
    "edge_on": 1,
    "spiral": 2,
}

# Pilot 2: 20 obrázkov
PILOT2_COUNTS = {
    "round_smooth": 5,
    "inbetween_smooth": 5,
    "edge_on": 5,
    "spiral": 5,
}

# Pilot 3: 20 obrázkov
PILOT3_COUNTS = {
    "round_smooth": 5,
    "inbetween_smooth": 5,
    "edge_on": 5,
    "spiral": 5,
}

# Pilot 4: 100 obrázkov
PILOT4_COUNTS = {
    "round_smooth": 25,
    "inbetween_smooth": 25,
    "edge_on": 25,
    "spiral": 25,
}

# V jednej štruktúre mám uložené nastavenie všetkých pilotných množín.
PILOT_CONFIGS = {
    "pilot1": PILOT1_COUNTS,
    "pilot2": PILOT2_COUNTS,
    "pilot3": PILOT3_COUNTS,
    "pilot4": PILOT4_COUNTS,
}

# Funkcia vyberie požadovaný počet obrázkov z každej triedy tak, aby sa obrázky medzi pilotnými množinami neopakovali.
def sample_without_overlap(df_pool: pd.DataFrame, counts_by_class: dict, random_state: int):
    """
    Vyberie obrázky po triedach bez prekryvu.
    Vráti:
    - sampled_df
    - remaining_df
    """
    sampled_parts = []
    remaining_df = df_pool.copy()

    for label, count in counts_by_class.items():
        class_df = remaining_df[remaining_df["label"] == label]

        if len(class_df) < count:
            raise ValueError(
                f"Nedostatok obrázkov pre triedu '{label}'. "
                f"Požadované: {count}, dostupné: {len(class_df)}"
            )

        sampled_class = class_df.sample(n=count, random_state=random_state)
        sampled_parts.append(sampled_class)

        # odstrániť ich z poolu, aby sa neopakovali v ďalších pilotoch
        remaining_df = remaining_df.drop(sampled_class.index)

    sampled_df = pd.concat(sampled_parts, axis=0)
    sampled_df = sampled_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    remaining_df = remaining_df.reset_index(drop=True)

    return sampled_df, remaining_df

# Pomocná funkcia vypíše počet obrázkov a rozloženie tried v konkrétnej vytvorenej množine.
def print_split_info(name: str, df: pd.DataFrame):
    print(f"\n{name.upper()}:")
    print(f"Počet obrázkov: {len(df)}")
    print("Počty tried:")
    print(df["label"].value_counts())


def main():
    if not TRAIN_LABELS_PATH.exists():
        raise FileNotFoundError(f"Neexistuje súbor: {TRAIN_LABELS_PATH}")

    train_df = pd.read_csv(TRAIN_LABELS_PATH)

    print("Načítaný súbor:", TRAIN_LABELS_PATH)
    print("Celkový počet riadkov v train:", len(train_df))
    print("\nPočty tried v train:")
    print(train_df["label"].value_counts())

    # Pracujem iba s tréningovou množinou, aby testovacia časť zostala nezávislá.
    remaining_df = train_df.copy()

    # Pilotné množiny vytváram postupne a vždy odoberiem už použité obrázky.
    for i, (pilot_name, pilot_counts) in enumerate(PILOT_CONFIGS.items(), start=1):
        pilot_df, remaining_df = sample_without_overlap(
            df_pool=remaining_df,
            counts_by_class=pilot_counts,
            random_state=RANDOM_SEED + i
        )

        pilot_df = pilot_df.copy()
        pilot_df["pilot_set"] = pilot_name

        output_path = LABELS_DIR / f"{pilot_name}_labels.csv"
        pilot_df.to_csv(output_path, index=False, encoding="utf-8")

        print_split_info(pilot_name, pilot_df)
        print("Uložené do:", output_path)

    remaining_output_path = LABELS_DIR / "train_labels_remaining_after_pilots.csv"
    remaining_df.to_csv(remaining_output_path, index=False, encoding="utf-8")

    print("\nZOSTÁVAJÚCI TRAIN PO ODOBRATÍ PILOTOV:")
    print("Počet obrázkov:", len(remaining_df))
    print("Počty tried:")
    print(remaining_df["label"].value_counts())
    print("Uložené do:", remaining_output_path)

    used_total = sum(sum(cfg.values()) for cfg in PILOT_CONFIGS.values())
    print("Spolu vybraných pilotných obrázkov:", used_total)


if __name__ == "__main__":
    main()