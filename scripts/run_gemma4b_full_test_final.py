from pathlib import Path
import os
import re
import base64
import requests
import pandas as pd

# Tento skript som použila na finálne spustenie modelu Gemma 3 4B na celej testovacej množine.

BASE_DIR = Path(__file__).resolve().parent.parent
LABELS_PATH = BASE_DIR / "labels" / "test_labels.csv"
IMAGES_DIR = BASE_DIR / "data_processed" / "split_dataset" / "test"
OUTPUT_PATH = BASE_DIR / "outputs" / "gemma4b_full_test_results_final.csv"


OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
MODEL_NAME = "google/gemma-3-4b-it"

# Skontrolujem, či je v prostredí nastavený API kľúč.
if not OPENROUTER_API_KEY:
    raise ValueError("Chýba OPENROUTER_API_KEY v environment variables.")


# FINÁLNY PROMPT = PROMPT 3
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

# Funkcia načíta už existujúci výsledkový CSV súbor, aby bolo možné pokračovať bez opakovania hotových obrázkov.
def load_existing_results(output_path: Path) -> pd.DataFrame:
    if output_path.exists():
        df_existing = pd.read_csv(output_path)
        print("Načítaný existujúci výsledkový súbor:", output_path)
        print("Počet už uložených riadkov:", len(df_existing))
        return df_existing
    return pd.DataFrame(columns=["image_name", "true_label", "pred_label", "correct", "raw_output"])


# Funkcia priebežne ukladá výsledky do CSV súboru, aby sa nestratili ani pri prerušení behu.
def save_results(results, output_path: Path):
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False, encoding="utf-8")


def main():
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Neexistuje súbor: {LABELS_PATH}")

    df = pd.read_csv(LABELS_PATH)

    if len(df) == 0:
        raise ValueError("test_labels.csv je prázdny.")

    existing_df = load_existing_results(OUTPUT_PATH)
    done_images = set(existing_df["image_name"].tolist()) if len(existing_df) > 0 else set()

    results = existing_df.to_dict(orient="records")

    print("Celkový počet testovacích obrázkov:", len(df))
    print("Počet už hotových obrázkov:", len(done_images))
    print("Zostáva spracovať:", len(df) - len(done_images))

    # Prejdem obrázky z pripraveného CSV súboru po jednom, aby sa ku každému uložila samostatná odpoveď modelu.
    for i, row in df.iterrows():
        image_name = row["image_name"]
        true_label = row["label"]

        if image_name in done_images:
            continue

        image_path = IMAGES_DIR / true_label / image_name

        if not image_path.exists():
            print(f"\nChýba obrázok: {image_path}")
            # Do zoznamu výsledkov uložím názov obrázka, skutočnú triedu, predikciu a surovú odpoveď modelu.
            results.append({
                "image_name": image_name,
                "true_label": true_label,
                "pred_label": None,
                "correct": False,
                "raw_output": f"ERROR: Missing image file: {image_path}"
            })
            save_results(results, OUTPUT_PATH)
            continue

        print(f"\nSpracovávam obrázok {i + 1}/{len(df)}: {image_name}")
        print(f"Skutočná trieda: {true_label}")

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

            # Do zoznamu výsledkov uložím názov obrázka, skutočnú triedu, predikciu a surovú odpoveď modelu.
            results.append({
                "image_name": image_name,
                "true_label": true_label,
                "pred_label": pred_label,
                "correct": correct,
                "raw_output": raw_output
            })

        except Exception as e:
            print("Chyba pri spracovaní:", str(e))
            # Do zoznamu výsledkov uložím názov obrázka, skutočnú triedu, predikciu a surovú odpoveď modelu.
            results.append({
                "image_name": image_name,
                "true_label": true_label,
                "pred_label": None,
                "correct": False,
                "raw_output": f"ERROR: {str(e)}"
            })

        save_results(results, OUTPUT_PATH)

    results_df = pd.DataFrame(results)
    accuracy = results_df["correct"].mean()

    print("Výsledky uložené do:", OUTPUT_PATH)
    print("Priebežná/finálna accuracy:", round(float(accuracy), 4))
    print("Počet riadkov vo výsledkoch:", len(results_df))
    print("Počet prázdnych alebo neparsovaných pred_label:", results_df["pred_label"].isna().sum())


if __name__ == "__main__":
    main()