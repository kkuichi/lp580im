from pathlib import Path
import pandas as pd

# Tento skript som použila na vygenerovanie krátkej ukážkovej LaTeX tabuľky z náhodných riadkov finálneho 4-triedneho datasetu.
BASE_DIR = Path(__file__).resolve().parent.parent
csv_path = BASE_DIR / "labels" / "final_4class_labels.csv"
output_path = BASE_DIR / "outputs" / "final_4class_labels_preview.tex"

df = pd.read_csv(csv_path)

preview = df[[
    "GalaxyID",
    "image_name",
    "label",
    "round_smooth_score",
    "inbetween_smooth_score",
    "edge_on_score",
    "spiral_score"
]].sample(n=10, random_state=42)

preview = preview.round(3)

# DataFrame prevediem priamo na LaTeX tabuľku.
latex_table = preview.to_latex(index=False)

with open(output_path, "w", encoding="utf-8") as f:
    f.write(latex_table)

print("LaTeX tabuľka uložená do:", output_path)