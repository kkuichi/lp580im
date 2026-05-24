from pathlib import Path
import os
import re
import base64
import requests
import pandas as pd

# Tento skript som použila na piaty pilotný beh so sprísnenou alternatívou promptu.

BASE_DIR = Path(__file__).resolve().parent.parent
LABELS_PATH = BASE_DIR / "labels" / "pilot5_labels.csv"
IMAGES_DIR = BASE_DIR / "data_processed" / "pilot_dataset" / "pilot5"
OUTPUT_PATH = BASE_DIR / "outputs" / "gemma4b_pilot5_100_results_fixed.csv"


OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
MODEL_NAME = "google/gemma-3-4b-it"

# Skontrolujem, či je v prostredí nastavený API kľúč. Bez neho by volanie modelu nefungovalo.
if not OPENROUTER_API_KEY:
    raise ValueError("Chýba OPENROUTER_API_KEY v environment variables.")


# NOVÝ OPRAVENÝ PROMPT 4
PROMPT = """You are classifying a galaxy image into exactly one of these four classes:

Classes:
1. round_smooth
- smooth galaxy
- approximately circular or nearly circular
- no visible spiral arms
- no edge-on disk

2. inbetween_smooth
- smooth galaxy
- no visible spiral arms
- no edge-on disk
- noticeably oval, elongated, or stretched
- use this class when the galaxy is smooth but clearly not round

3. edge_on
- galaxy seen from the side
- thin, narrow, elongated disk clearly dominates the image
- side-on disk view must be obvious
- do not choose this class just because the galaxy is elongated, tilted, has a bright core, or has a dark band

4. spiral
- visible curved spiral arms or a clear winding spiral pattern
- use this class only when spiral structure is actually visible
- do not choose this class based only on asymmetry, clumpiness, a bright central core, or a generic disk-like appearance

Decision process:
Step 1: choose edge_on only if a thin side-on disk is clearly visible.
Step 2: if not edge_on, choose spiral only if curved spiral arms or a winding spiral pattern are clearly visible.
Step 3: if neither edge_on nor spiral applies, choose between round_smooth and inbetween_smooth.
Step 4: prefer inbetween_smooth over round_smooth whenever the galaxy is visibly oval or elongated.
Step 5: choose round_smooth only if the galaxy is genuinely close to circular.

Important rules:
- Base the decision only on visible morphology in the image.
- Do not invent details that are not clearly visible.
- Do not use spiral as a default fallback.
- If spiral arms are not clearly visible, do not choose spiral.
- If the object is smooth and not circular, prefer inbetween_smooth.
- If the object is smooth and close to circular, choose round_smooth.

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
def parse_label(raw_output: str) -> str | None:
    match = re.search(r"label:\s*([a-zA-Z_]+)", raw_output)
    if not match:
        return None

    pred_label = match.group(1).strip()
    if pred_label not in VALID_LABELS:
        return None

    return pred_label


def main():
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Neexistuje súbor: {LABELS_PATH}")

    df = pd.read_csv(LABELS_PATH)

    if len(df) == 0:
        raise ValueError("pilot5_labels.csv je prázdny.")

    results = []

    # Prejdem obrázky z pripraveného CSV súboru po jednom, aby sa ku každému uložila samostatná odpoveď modelu.
    for i, row in df.iterrows():
        image_name = row["image_name"]
        true_label = row["label"]
        image_path = IMAGES_DIR / true_label / image_name

        if not image_path.exists():
            raise FileNotFoundError(f"Neexistuje obrázok: {image_path}")

        print(f"\nSpracovávam obrázok {i + 1}/{len(df)}: {image_name}")
        print(f"Skutočná trieda: {true_label}")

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
            print("Response text:")
            print(response.text)
            raise RuntimeError(f"OpenRouter request zlyhal. HTTP status: {response.status_code}")

        # Z úspešnej odpovede vyberiem text, ktorý vygeneroval model.
        data = response.json()
        raw_output = data["choices"][0]["message"]["content"]

        print("Raw output:")
        print(raw_output)

        pred_label = parse_label(raw_output)
        # Výsledok označím ako správny iba vtedy, keď sa predikovaná trieda zhoduje so skutočnou triedou.
        correct = pred_label == true_label if pred_label is not None else False

        print("Predikovaná trieda:", pred_label)

        # Do zoznamu výsledkov uložím názov obrázka, skutočnú triedu, predikciu a surovú odpoveď modelu.
        results.append({
            "image_name": image_name,
            "true_label": true_label,
            "pred_label": pred_label,
            "correct": correct,
            "raw_output": raw_output
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    accuracy = results_df["correct"].mean()

    print("Výsledky uložené do:", OUTPUT_PATH)
    print("Pilot accuracy:", round(float(accuracy), 4))
    print("\nVýsledná tabuľka:")
    print(results_df)


if __name__ == "__main__":
    main()