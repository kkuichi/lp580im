from pathlib import Path
import os
import re
import base64
import requests
import pandas as pd

# Tento skript som použila na druhý pilotný beh modelu Gemma 3 4B na dvadsiatich obrázkoch s rozšíreným promptom.

BASE_DIR = Path(__file__).resolve().parent.parent
LABELS_PATH = BASE_DIR / "labels" / "pilot2_labels.csv"
IMAGES_DIR = BASE_DIR / "data_processed" / "pilot_dataset" / "pilot2"
OUTPUT_PATH = BASE_DIR / "outputs" / "gemma4b_pilot2_20_results_fixed.csv"


OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
MODEL_NAME = "google/gemma-3-4b-it"

# Skontrolujem, či je v prostredí nastavený API kľúč.
if not OPENROUTER_API_KEY:
    raise ValueError("Chýba OPENROUTER_API_KEY v environment variables.")


PROMPT = """You are classifying a galaxy image into exactly one of these four classes:

1. round_smooth
- smooth galaxy
- approximately round or nearly round shape
- no visible spiral arms
- no obvious edge-on disk structure

2. inbetween_smooth
- smooth galaxy
- not fully round, slightly elongated or oval
- no visible spiral arms
- no clear edge-on disk

3. edge_on
- galaxy seen from the side
- clearly elongated thin disk structure
- appearance dominated by side-on disk shape
- spiral arms are not clearly visible as face-on arms

4. spiral
- visible spiral arms or clear spiral structure
- not edge-on
- disk is seen sufficiently face-on or tilted so spiral pattern is visible

Important rules:
- Base the decision only on visible morphology in the image.
- Do not assume details that are not clearly visible.
- Do not invent spiral arms, dust lanes, or structures unless they are visually evident.
- If the image is ambiguous, choose the closest class based on visible shape only.

When choosing between edge_on and spiral:
- choose edge_on only if the galaxy is primarily seen side-on as a thin elongated disk
- choose spiral only if spiral arms are clearly visible

When choosing between round_smooth and inbetween_smooth:
- choose round_smooth if the object is close to circular
- choose inbetween_smooth if it is smooth but noticeably oval or elongated

First, briefly assess each of the four classes in one short line.
Then output the final result exactly in this format:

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
        raise ValueError("pilot2_labels.csv je prázdny.")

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