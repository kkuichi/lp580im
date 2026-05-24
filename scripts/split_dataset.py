from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Tento skript som použila na rozdelenie finálneho 4-triedneho datasetu na train, validation a test množinu.

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_CSV = BASE_DIR / "labels" / "final_4class_labels.csv"
OUTPUT_DIR = BASE_DIR / "labels"

TRAIN_CSV = OUTPUT_DIR / "train_labels.csv"
VAL_CSV = OUTPUT_DIR / "val_labels.csv"
TEST_CSV = OUTPUT_DIR / "test_labels.csv"


df = pd.read_csv(INPUT_CSV)

# Najprv skontrolujem, či finálny súbor labelov obsahuje základné povinné stĺpce.
required_columns = ["GalaxyID", "image_name", "label"]
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    raise ValueError(f"Vstupný CSV súbor nemá potrebné stĺpce: {missing_columns}")


# SPLIT: 80, 10, 10

# Dataset rozdelím stratifikovane, aby sa pomer tried zachoval aj v jednotlivých množinách.
train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    stratify=df["label"],
    random_state=42
)

# Z dočasnej množiny vytvorím validačnú a testovaciu časť v rovnakom pomere.
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=42
)


train_df.to_csv(TRAIN_CSV, index=False)
val_df.to_csv(VAL_CSV, index=False)
test_df.to_csv(TEST_CSV, index=False)


# VÝPIS -------------------------------------------------

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

print("\nPočty tried v train:")
print(train_df["label"].value_counts())

print("\nPočty tried vo validation:")
print(val_df["label"].value_counts())

print("\nPočty tried v test:")
print(test_df["label"].value_counts())

print("\nSúbory uložené do:")
print(TRAIN_CSV)
print(VAL_CSV)
print(TEST_CSV)