from pathlib import Path
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

# Tento skript som použila na vyhodnotenie výsledkov štvrtého pilotného behu modelu Gemma 3 4B.
# Počíta presnosť, konfúznu maticu, report a zoznam chybných predikcií.


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "outputs" / "gemma4b_pilot4_100_results_fixed.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

CM_PATH = OUTPUT_DIR / "gemma4b_pilot4_confusion_matrix.csv"
MISCLASS_PATH = OUTPUT_DIR / "gemma4b_pilot4_misclassified.csv"
SUMMARY_PATH = OUTPUT_DIR / "gemma4b_pilot4_analysis.txt"

LABEL_ORDER = ["round_smooth", "inbetween_smooth", "edge_on", "spiral"]

# Hlavná funkcia spúšťa celý postup skriptu v správnom poradí.
def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Neexistuje súbor: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    print("Počet riadkov:", len(df))
    print("\nPrvé riadky:")
    print(df.head())

    # Do analýzy pilotu beriem iba odpovede, z ktorých sa podarilo vyparsovať platný label.
    eval_df = df.dropna(subset=["pred_label"]).copy()
    eval_df = eval_df[eval_df["pred_label"].isin(LABEL_ORDER)].copy()

    print("\nPočet riadkov použitých na analýzu:", len(eval_df))

    # Accuracy vypočítam ako podiel správnych predikcií v pilotnej množine.
    accuracy = (eval_df["true_label"] == eval_df["pred_label"]).mean()
    print(f"\nPilot4 accuracy: {accuracy:.4f}")


    print("\nPočty skutočných tried:")
    print(eval_df["true_label"].value_counts())


    print("\nPočty predikovaných tried:")
    print(eval_df["pred_label"].value_counts())


    cm = confusion_matrix(
        eval_df["true_label"],
        eval_df["pred_label"],
        labels=LABEL_ORDER
    )

    cm_df = pd.DataFrame(cm, index=LABEL_ORDER, columns=LABEL_ORDER)
    # Konfúznu maticu ukladám aj ako CSV, aby bolo možné presne skontrolovať zámeny medzi triedami.
    cm_df.to_csv(CM_PATH, encoding="utf-8")

    print("\nConfusion matrix:")
    print(cm_df)


    report = classification_report(
        eval_df["true_label"],
        eval_df["pred_label"],
        labels=LABEL_ORDER,
        zero_division=0,
        digits=4
    )

    print("\nClassification report:")
    print(report)

    # Vyberiem si chybné predikcie, aby som videla, pri ktorých triedach model zlyháva.
    misclassified_df = eval_df[eval_df["true_label"] != eval_df["pred_label"]].copy()
    misclassified_df.to_csv(MISCLASS_PATH, index=False, encoding="utf-8")

    print("\nPočet chybných predikcií:", len(misclassified_df))

    # Z chýb spočítam najčastejšie dvojice skutočná trieda -> predikovaná trieda.
    pair_counts = (
        misclassified_df.groupby(["true_label", "pred_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    print("\nNajčastejšie zámeny:")
    print(pair_counts)

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write(f"Pilot4 accuracy: {accuracy:.4f}\n\n")

        f.write("Počty skutočných tried:\n")
        f.write(eval_df["true_label"].value_counts().to_string())
        f.write("\n\n")

        f.write("Počty predikovaných tried:\n")
        f.write(eval_df["pred_label"].value_counts().to_string())
        f.write("\n\n")

        f.write("Confusion matrix:\n")
        f.write(cm_df.to_string())
        f.write("\n\n")

        f.write("Classification report:\n")
        f.write(report)
        f.write("\n\n")

        f.write("Najčastejšie zámeny:\n")
        if len(pair_counts) > 0:
            f.write(pair_counts.to_string(index=False))
        else:
            f.write("Žiadne chybné zámeny.")
        f.write("\n")

    print("\nUložené súbory:")
    print(CM_PATH)
    print(MISCLASS_PATH)
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()