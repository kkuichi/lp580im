from pathlib import Path
import os
import re
import base64
import requests
import pandas as pd

# Tento skript som použila na opätovné spracovanie testovacích obrázkov, pri ktorých Gemma 3 4B pôvodne nevrátila platný výstup.

BASE_DIR = Path(__file__).resolve().parent.parent

FULL_RESULTS_PATH = BASE_DIR / "outputs" / "gemma4b_full_test_results_final.csv"
TEST_LABELS_PATH = BASE_DIR / "labels" / "test_labels.csv"
TEST_IMAGES_DIR = BASE_DIR / "data_processed" / "split_dataset" / "test"

OUTPUT_RETRY_PATH = BASE_DIR / "outputs" / "gemma4b_full_test_missing_rerun.csv"


OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
MODEL_NAME = "google/gemma-3-4b-it"

# Skontrolujem, či je v prostredí nastavený API kľúč.
if not OPENROUTER_API_KEY:
    raise ValueError("Chýba OPENROUTER_API_KEY v environment variables.")


PROMPT = """You are classifying a galaxy image into exactly one of these four classes:

Classes:
1. edge_on
- galaxy seen from the side
- thin elongated disk
- side-on morphology dominates the image
- do not choose this class unless the disk-like side view is clear

2. spiral
- galaxy shows spiral structure, curved arms, disk features, or visible asymmetric/clumpy arm-like structure
- the spiral pattern does not need to be perfectly clear
- do not choose this class if the galaxy is clearly edge-on

3. round_smooth
- smooth galaxy
- approximately circular or nearly circular
- no visible spiral structure
- no edge-on disk
- choose this only if the object is truly close to round

4. inbetween_smooth
- smooth galaxy
- no visible spiral structure
- no edge-on disk
- noticeably oval, elongated, or stretched
- choose this when the galaxy is smooth but clearly not round

Decision process:
Step 1: decide whether the galaxy is clearly edge_on.
Step 2: if not edge_on, decide whether there is any visible spiral or disk structure suggesting spiral.
Step 3: if neither edge_on nor spiral, decide between round_smooth and inbetween_smooth based on how circular versus elongated the galaxy appears.

Important rules:
- Base the decision only on visible morphology in the image.
- Do not invent details that are not visible.
- Do not use round_smooth as a default fallback when uncertain.
- If the galaxy is smooth but visibly oval, prefer inbetween_smooth over round_smooth.
- If there is any plausible visible spiral structure, prefer spiral over smooth classes.

Return exactly in this format:

label: <one_class_name>
reason: <short explanation based only on visible features>
"""

# Povolené triedy používam pri kontrole, či model vrátil platnú odpoveď.
VALID_LABELS = {"round_smooth", "inbetween_smooth", "edge_on", "spiral"}


# Funkcia načíta obrázok a prevedie ho do Base64, aby sa dal poslať cez API ako obrazový vstup.
def encode_image_to_base64(image_path: Path) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# Funkcia z textovej odpovede modelu vytiahne hodnotu za riadkom label: a overí, či patrí medzi povolené triedy.
def parse_label(raw_output: str):
    if not isinstance(raw_output, str):
        return None

    match = re.search(r"label:\s*([a-zA-Z_]+)", raw_output)
    if not match:
        return None

    pred_label = match.group(1).strip()
    if pred_label not in VALID_LABELS:
        return None

    return pred_label


def main():
    if not FULL_RESULTS_PATH.exists():
        raise FileNotFoundError(f"Neexistuje súbor: {FULL_RESULTS_PATH}")

    if not TEST_LABELS_PATH.exists():
        raise FileNotFoundError(f"Neexistuje súbor: {TEST_LABELS_PATH}")

    results_df = pd.read_csv(FULL_RESULTS_PATH)
    test_df = pd.read_csv(TEST_LABELS_PATH)

    # problematické riadky = pred_label chýba alebo je mimo povolených tried
    missing_df = results_df[
        results_df["pred_label"].isna() |
        (~results_df["pred_label"].isin(list(VALID_LABELS)))
    ].copy()

    print("Počet problematických riadkov:", len(missing_df))

    if len(missing_df) == 0:
        print("Nie je čo opravovať.")
        pd.DataFrame(columns=["image_name", "true_label", "pred_label", "correct", "raw_output"]).to_csv(
            OUTPUT_RETRY_PATH, index=False, encoding="utf-8"
        )
        return

    retry_rows = []

    for i, row in missing_df.iterrows():
        image_name = row["image_name"]

        test_row = test_df[test_df["image_name"] == image_name]
        if len(test_row) == 0:
            print(f"V test_labels.csv sa nenašiel obrázok: {image_name}")
            retry_rows.append({
                "image_name": image_name,
                "true_label": None,
                "pred_label": None,
                "correct": False,
                "raw_output": f"ERROR: image_name not found in test_labels.csv: {image_name}"
            })
            continue

        true_label = test_row.iloc[0]["label"]
        image_path = TEST_IMAGES_DIR / true_label / image_name

        print(f"\nRetry {len(retry_rows)+1}/{len(missing_df)}: {image_name}")
        print("Skutočná trieda:", true_label)

        if not image_path.exists():
            print("Chýba obrázok:", image_path)
            retry_rows.append({
                "image_name": image_name,
                "true_label": true_label,
                "pred_label": None,
                "correct": False,
                "raw_output": f"ERROR: Missing image file: {image_path}"
            })
            continue

        try:
            # Obrázok zakódujem do Base64, pretože API ho prijíma ako textový data URL vstup.
            image_b64 = encode_image_to_base64(image_path)


            # Pripravím hlavičky HTTP požiadavky s autorizáciou pre OpenRouter.
            headers = {
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            }

            # Payload obsahuje názov modelu, prompt a samotný obrázok galaxie.
            payload = {
                "model": MODEL_NAME,
                "temperature": 0,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": PROMPT},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_b64}"
                                }
                            }
                        ]
                    }
                ]
            }

            # Pošlem požiadavku na OpenRouter a čakám na odpoveď modelu.
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=120
            )

            print("HTTP status:", response.status_code)

            if response.status_code != 200:
                raw_output = f"HTTP {response.status_code}: {response.text}"
                pred_label = None
            else:
                # Z úspešnej odpovede vyberiem text, ktorý vygeneroval model.
                data = response.json()
                raw_output = data["choices"][0]["message"]["content"]
                pred_label = parse_label(raw_output)

            print("Predikovaná trieda:", pred_label)
            print("Raw output:")
            print(raw_output)

            # Výsledok označím ako správny iba vtedy, keď sa predikovaná trieda zhoduje so skutočnou triedou.
            correct = pred_label == true_label if pred_label is not None else False

            retry_rows.append({
                "image_name": image_name,
                "true_label": true_label,
                "pred_label": pred_label,
                "correct": correct,
                "raw_output": raw_output
            })

        except Exception as e:
            print("Chyba pri spracovaní:", str(e))
            retry_rows.append({
                "image_name": image_name,
                "true_label": true_label,
                "pred_label": None,
                "correct": False,
                "raw_output": f"ERROR: {str(e)}"
            })

    retry_df = pd.DataFrame(retry_rows)
    retry_df.to_csv(OUTPUT_RETRY_PATH, index=False, encoding="utf-8")

    print("Retry výsledky uložené do:", OUTPUT_RETRY_PATH)
    print("Počet retry riadkov:", len(retry_df))
    print("Počet stále neparsovaných pred_label:", retry_df["pred_label"].isna().sum())


if __name__ == "__main__":
    main()