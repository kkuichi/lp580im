from pathlib import Path
import pandas as pd

# Tento skript som použila na vytvorenie vlastných štyroch tried z pôvodných pravdepodobnostných anotácií Galaxy Zoo.



BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_CSV = BASE_DIR / "data_raw" / "training_solutions_rev1.csv"
OUTPUT_CSV = BASE_DIR / "labels" / "final_4class_labels.csv"

# Prah istoty
THRESHOLD = 0.80


# Tu mapujem moje finálne triedy na pôvodné stĺpce z Galaxy Zoo rozhodovacieho stromu.
CLASS_MAP = {
    "round_smooth": "Class7.1",
    "inbetween_smooth": "Class7.2",
    "edge_on": "Class2.1",
    "spiral": "Class4.1",
}



if not INPUT_CSV.exists():
    raise FileNotFoundError(f"Nenašiel sa vstupný súbor: {INPUT_CSV}")

df = pd.read_csv(INPUT_CSV)

# Overím, či vstupné CSV obsahuje všetky stĺpce, ktoré potrebujem na odvodenie tried.
required_columns = ["GalaxyID"] + list(CLASS_MAP.values())
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    raise ValueError(f"V CSV chýbajú stĺpce: {missing_columns}")

df["GalaxyID"] = pd.to_numeric(df["GalaxyID"], errors="coerce").astype("Int64")

# Pre každú moju triedu si vytvorím samostatný score stĺpec, aby bol výstup čitateľnejší.
for label_name, source_col in CLASS_MAP.items():
    df[f"{label_name}_score"] = df[source_col]


# -------------------------------------------------
# PRIRADENIE TRIEDY
# -------------------------------------------------
# Funkcia priradí galaxii jednu finálnu triedu podľa toho, ktorá hodnota prekročí zvolený prah istoty.
def assign_label(row):
    passed_classes = []

    for label_name in CLASS_MAP.keys():
        score = row[f"{label_name}_score"]
        if score >= THRESHOLD:
            passed_classes.append(label_name)

    # iba tie galaxie, kde presne jedna trieda prešla prah
    if len(passed_classes) == 1:
        return passed_classes[0]

    return "reject"


df["label"] = df.apply(assign_label, axis=1)

# Nejednoznačné prípady vyradím, pretože nechcem, aby zhoršovali tréning a vyhodnotenie.
filtered_df = df[df["label"] != "reject"].copy()


filtered_df["image_name"] = filtered_df["GalaxyID"].astype(str) + ".jpg"

# Do finálneho CSV ukladám iba stĺpce, ktoré budem ďalej používať v experimente.
output_columns = [
    "GalaxyID",
    "image_name",
    "label",
    "round_smooth_score",
    "inbetween_smooth_score",
    "edge_on_score",
    "spiral_score",
]

filtered_df[output_columns].to_csv(OUTPUT_CSV, index=False)


# VÝPIS -------------------------------------------------

print("Vstupný počet galaxií:", len(df))
print("Počet prijatých galaxií:", len(filtered_df))
print("Výstupný súbor:", OUTPUT_CSV)

print("\nPočty tried:")
print(filtered_df["label"].value_counts())

print("\nUkážka výsledku:")
print(filtered_df[output_columns].head())