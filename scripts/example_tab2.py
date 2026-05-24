from pathlib import Path
import pandas as pd

# Tento skript som použila na vygenerovanie LaTeX tabuľky z histórie tréningu modelu ResNet18.
BASE_DIR = Path(__file__).resolve().parent.parent
csv_path = BASE_DIR / "outputs" / "resnet18_training_history.csv"
output_path = BASE_DIR / "outputs" / "resnet18_training_history_preview.tex"

df = pd.read_csv(csv_path)

df = df.rename(columns={
    "epoch": "Epoch",
    "train_loss": "Train loss",
    "train_acc": "Train acc",
    "val_loss": "Val loss",
    "val_acc": "Val acc"
})
# Hodnoty zaokrúhlim, aby LaTeX tabuľka neobsahovala zbytočne dlhé desatinné čísla.
df = df.round(6)

# Históriu tréningu prevediem na LaTeX tabuľku.
latex_table = df.to_latex(index=False)

with open(output_path, "w", encoding="utf-8") as f:
    f.write(latex_table)


print("LaTeX tabuľka uložená do:", output_path)