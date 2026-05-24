from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Tento skript som použila na finálne vyhodnotenie výsledkov modelu Gemma 3 4B na testovacej množine.
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "outputs" / "gemma4b_full_test_results_final_merged.csv"

METRICS_PATH = BASE_DIR / "outputs" / "gemma4b_test_metrics_final.csv"
REPORT_PATH = BASE_DIR / "outputs" / "gemma4b_test_report_final.txt"
CM_CSV_PATH = BASE_DIR / "outputs" / "gemma4b_confusion_matrix_final.csv"
CM_PNG_PATH = BASE_DIR / "outputs" / "gemma4b_confusion_matrix_final.png"

LABEL_ORDER = ["round_smooth", "inbetween_smooth", "edge_on", "spiral"]


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Neexistuje vstupný súbor: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    print("Počet všetkých riadkov:", len(df))

    # Do hodnotenia beriem len riadky, kde sa podarilo získať platnú predikovanú triedu.
    eval_df = df.dropna(subset=["pred_label"]).copy()
    eval_df = eval_df[eval_df["pred_label"].isin(LABEL_ORDER)].copy()

    print("Počet riadkov použitých na vyhodnotenie:", len(eval_df))

    # Oddelím skutočné a predikované triedy, ktoré potom vstupujú do metrík.
    y_true = eval_df["true_label"]
    y_pred = eval_df["pred_label"]


    # GLOBÁLNE METRIKY
    # Vypočítam celkovú presnosť a potom aj makro a vážené metriky.
    accuracy = accuracy_score(y_true, y_pred)

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    metrics_df = pd.DataFrame([{
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted
    }])
    # Vypočítané metriky uložím do CSV, aby sa dali použiť v práci alebo pri kontrole výsledkov.
    metrics_df.to_csv(METRICS_PATH, index=False, encoding="utf-8")

    # Textový classification report ukladám kvôli presným hodnotám pre každú triedu.
    class_report_text = classification_report(
        y_true,
        y_pred,
        labels=LABEL_ORDER,
        digits=4,
        zero_division=0
    )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("=== GEMMA 4B TEST RESULTS ===\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Precision (macro): {precision_macro:.4f}\n")
        f.write(f"Recall (macro): {recall_macro:.4f}\n")
        f.write(f"F1-score (macro): {f1_macro:.4f}\n")
        f.write(f"Precision (weighted): {precision_weighted:.4f}\n")
        f.write(f"Recall (weighted): {recall_weighted:.4f}\n")
        f.write(f"F1-score (weighted): {f1_weighted:.4f}\n\n")
        f.write("=== CLASSIFICATION REPORT ===\n")
        f.write(class_report_text)


    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)

    cm_df = pd.DataFrame(cm, index=LABEL_ORDER, columns=LABEL_ORDER)
    # Konfúznu maticu ukladám aj ako CSV, aby bolo možné presne skontrolovať zámeny medzi triedami.
    cm_df.to_csv(CM_CSV_PATH, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABEL_ORDER)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=True)


    ax.set_xlabel("Predikovaná trieda")
    ax.set_ylabel("Skutočná trieda")
    ax.set_title("Confusion Matrix - Gemma 3 4B")

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(CM_PNG_PATH, dpi=300, bbox_inches="tight")
    plt.close()


    # VÝPIS -------------------------------------------------

    print("\n=== TEST VÝSLEDKY ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision (macro): {precision_macro:.4f}")
    print(f"Recall (macro): {recall_macro:.4f}")
    print(f"F1-score (macro): {f1_macro:.4f}")
    print(f"Precision (weighted): {precision_weighted:.4f}")
    print(f"Recall (weighted): {recall_weighted:.4f}")
    print(f"F1-score (weighted): {f1_weighted:.4f}")

    print("\n=== CLASSIFICATION REPORT ===")
    print(class_report_text)

    print("\nUložené súbory:")
    print(METRICS_PATH)
    print(REPORT_PATH)
    print(CM_CSV_PATH)
    print(CM_PNG_PATH)


if __name__ == "__main__":
    main()