from pathlib import Path
import pandas as pd

# Tento skript som použila na zlúčenie pôvodných a opakovane spracovaných výsledkov Gemma 3 4B.
BASE_DIR = Path(__file__).resolve().parent.parent

FULL_RESULTS_PATH = BASE_DIR / "outputs" / "gemma4b_full_test_results_final.csv"
RETRY_RESULTS_PATH = BASE_DIR / "outputs" / "gemma4b_full_test_missing_rerun.csv"
MERGED_OUTPUT_PATH = BASE_DIR / "outputs" / "gemma4b_full_test_results_final_merged.csv"


def main():
    if not FULL_RESULTS_PATH.exists():
        raise FileNotFoundError(f"Neexistuje súbor: {FULL_RESULTS_PATH}")

    if not RETRY_RESULTS_PATH.exists():
        raise FileNotFoundError(f"Neexistuje súbor: {RETRY_RESULTS_PATH}")

    # Načítam pôvodný beh výsledkov Gemmy.
    full_df = pd.read_csv(FULL_RESULTS_PATH)
    # Načítam opakovane spracované riadky, ktoré mali pôvodne problém s výstupom.
    retry_df = pd.read_csv(RETRY_RESULTS_PATH)

    print("Počet riadkov v pôvodnom full súbore:", len(full_df))
    print("Počet riadkov v retry súbore:", len(retry_df))

    if len(retry_df) == 0:
        full_df.to_csv(MERGED_OUTPUT_PATH, index=False, encoding="utf-8")
        print("\nRetry súbor je prázdny, ukladal sa len pôvodný full súbor.")
        print("Výstup:", MERGED_OUTPUT_PATH)
        return

    # Retry výsledky prevediem na mapu podľa názvu obrázka, aby sa dali rýchlo dohľadať.
    retry_map = retry_df.set_index("image_name").to_dict(orient="index")

    replaced = 0
    # Sem budem ukladať finálne riadky po zlúčení pôvodných a opravených výsledkov.
    merged_rows = []

    # Prejdem každý pôvodný výsledok a podľa potreby ho nahradím opraveným výstupom.
    for _, row in full_df.iterrows():
        image_name = row["image_name"]

        if image_name in retry_map:
            merged_rows.append({
                "image_name": image_name,
                "true_label": retry_map[image_name]["true_label"],
                "pred_label": retry_map[image_name]["pred_label"],
                "correct": retry_map[image_name]["correct"],
                "raw_output": retry_map[image_name]["raw_output"],
            })
            replaced += 1
        else:
            merged_rows.append(row.to_dict())

    merged_df = pd.DataFrame(merged_rows)
    merged_df.to_csv(MERGED_OUTPUT_PATH, index=False, encoding="utf-8")

    print("Nahradené riadky z retry súboru:", replaced)
    print("Počet riadkov vo výslednom súbore:", len(merged_df))
    print("Počet prázdnych pred_label po zlúčení:", merged_df["pred_label"].isna().sum())
    print("Výstupný súbor:", MERGED_OUTPUT_PATH)


if __name__ == "__main__":
    main()