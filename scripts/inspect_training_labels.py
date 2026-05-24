from pathlib import Path
import pandas as pd

# Tento skript som použila na rýchlu kontrolu pôvodného CSV súboru s anotáciami z Kaggle datasetu.


BASE_DIR = Path(__file__).resolve().parent.parent
csv_path = BASE_DIR / "data_raw" / "training_solutions_rev1.csv"

df = pd.read_csv(csv_path)

print("Počet riadkov:", len(df))
print("Počet stĺpcov:", len(df.columns))
print("\nPrvých 10 stĺpcov:")
print(df.columns[:10].tolist())

print("\nPrvých 5 riadkov:")
print(df.head())