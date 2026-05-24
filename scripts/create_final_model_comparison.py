from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Tento skript som použila na vytvorenie finálnych porovnávacích tabuliek a grafu pre modely ResNet18 a Gemma 3 4B.

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

MAIN_METRICS_CSV = OUTPUT_DIR / "model_comparison_main_metrics_final.csv"
CLASS_F1_CSV = OUTPUT_DIR / "model_comparison_f1_by_class_final.csv"
CLASS_METRICS_CSV = OUTPUT_DIR / "model_comparison_class_metrics_final.csv"
F1_PLOT_PATH = OUTPUT_DIR / "model_comparison_f1_by_class_final.png"

# -------------------------------------------------
# RESNET18 - FINÁLNE VÝSLEDKY
# -------------------------------------------------
# Finálne hlavné metriky ResNet18 a Gemma 3 4B zadávam ručne podľa výsledkov vyhodnotenia.
resnet_main = {
    "Accuracy": 0.9847,
    "Precision (macro)": 0.9752,
    "Recall (macro)": 0.9730,
    "F1-score (macro)": 0.9740,
    "Precision (weighted)": 0.9849,
    "Recall (weighted)": 0.9847,
    "F1-score (weighted)": 0.9847,
}

resnet_class = {
    "round_smooth": {
        "precision": 0.9837,
        "recall": 0.9603,
        "f1": 0.9719,
        "support": 126,
    },
    "inbetween_smooth": {
        "precision": 0.9296,
        "recall": 0.9565,
        "f1": 0.9429,
        "support": 69,
    },
    "edge_on": {
        "precision": 1.0000,
        "recall": 0.9774,
        "f1": 0.9886,
        "support": 177,
    },
    "spiral": {
        "precision": 0.9876,
        "recall": 0.9979,
        "f1": 0.9927,
        "support": 479,
    },
}

# -------------------------------------------------
# GEMMA 3 4B - FINÁLNE VÝSLEDKY
# -------------------------------------------------
gemma_main = {
    "Accuracy": 0.7098,
    "Precision (macro)": 0.5841,
    "Recall (macro)": 0.5145,
    "F1-score (macro)": 0.5349,
    "Precision (weighted)": 0.6834,
    "Recall (weighted)": 0.7098,
    "F1-score (weighted)": 0.6861,
}

gemma_class = {
    "round_smooth": {
        "precision": 0.5306,
        "recall": 0.4127,
        "f1": 0.4643,
        "support": 126,
    },
    "inbetween_smooth": {
        "precision": 0.2500,
        "recall": 0.1014,
        "f1": 0.1443,
        "support": 69,
    },
    "edge_on": {
        "precision": 0.8201,
        "recall": 0.6441,
        "f1": 0.7215,
        "support": 177,
    },
    "spiral": {
        "precision": 0.7355,
        "recall": 0.8998,
        "f1": 0.8094,
        "support": 479,
    },
}

LABEL_ORDER = ["round_smooth", "inbetween_smooth", "edge_on", "spiral"]

# Funkcia vytvorí tabuľku s hlavnými metrikami oboch modelov.
def create_main_metrics_table():
    rows = []
    for metric_name in resnet_main.keys():
        rows.append({
            "metric": metric_name,
            "ResNet18": resnet_main[metric_name],
            "Gemma 3 4B": gemma_main[metric_name],
        })

    df = pd.DataFrame(rows)
    df.to_csv(MAIN_METRICS_CSV, index=False, encoding="utf-8")
    return df

# Funkcia vytvorí podrobnejšiu tabuľku metrík podľa jednotlivých tried.
def create_class_metrics_table():
    rows = []

    for label in LABEL_ORDER:
        rows.append({
            "class": label,
            "ResNet18_precision": resnet_class[label]["precision"],
            "Gemma 3 4B_precision": gemma_class[label]["precision"],
            "ResNet18_recall": resnet_class[label]["recall"],
            "Gemma 3 4B_recall": gemma_class[label]["recall"],
            "ResNet18_f1": resnet_class[label]["f1"],
            "Gemma 3 4B_f1": gemma_class[label]["f1"],
            "support": resnet_class[label]["support"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(CLASS_METRICS_CSV, index=False, encoding="utf-8")
    return df

# Funkcia pripraví jednoduchú tabuľku F1-skóre pre porovnávací graf.
def create_f1_table():
    rows = []

    for label in LABEL_ORDER:
        rows.append({
            "class": label,
            "ResNet18": resnet_class[label]["f1"],
            "Gemma 3 4B": gemma_class[label]["f1"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(CLASS_F1_CSV, index=False, encoding="utf-8")
    return df

# Funkcia vykreslí stĺpcový graf F1-skóre pre jednotlivé triedy.
def create_f1_plot(f1_df: pd.DataFrame):
    x = range(len(f1_df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(
        [i - width / 2 for i in x],
        f1_df["ResNet18"],
        width=width,
        label="ResNet18"
    )
    ax.bar(
        [i + width / 2 for i in x],
        f1_df["Gemma 3 4B"],
        width=width,
        label="Gemma 3 4B"
    )

    ax.set_xticks(list(x))
    ax.set_xticklabels(f1_df["class"], rotation=20, ha="right")
    ax.set_ylabel("F1-score")
    ax.set_title("Porovnanie F1-skóre modelov podľa jednotlivých tried")
    ax.set_ylim(0, 1.05)
    ax.legend()

    plt.tight_layout()
    # Hotový graf uložím do priečinka outputs.
    plt.savefig(F1_PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    main_df = create_main_metrics_table()
    class_df = create_class_metrics_table()
    f1_df = create_f1_table()
    create_f1_plot(f1_df)

    print("\nHlavné metriky:")
    print(main_df)

    print("\nMetriky podľa tried:")
    print(class_df)

    print("\nF1-score podľa tried:")
    print(f1_df)

    print("\nUložené súbory:")
    print(MAIN_METRICS_CSV)
    print(CLASS_METRICS_CSV)
    print(CLASS_F1_CSV)
    print(F1_PLOT_PATH)


if __name__ == "__main__":
    main()