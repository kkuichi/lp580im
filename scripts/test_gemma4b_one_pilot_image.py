from pathlib import Path
import os
import base64
import requests
import pandas as pd

# Tento skript som použila na technický test jedného obrázka cez OpenRouter API ešte pred dávkovými behmi.

BASE_DIR = Path(__file__).resolve().parent.parent
LABELS_PATH = BASE_DIR / "labels" / "pilot1_labels.csv"
IMAGES_DIR = BASE_DIR / "data_processed" / "pilot_dataset" / "pilot1"


OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
MODEL_NAME = "google/gemma-3-4b-it"


# Skontrolujem, či je v prostredí nastavený API kľúč. Bez neho by volanie modelu nefungovalo.
if not OPENROUTER_API_KEY:
    raise ValueError("Chýba OPENROUTER_API_KEY v environment variables.")


# JEDNODUCHÝ TESTOVACÍ PROMPT
PROMPT = """You are classifying a galaxy image into exactly one of these four classes:
- round_smooth
- inbetween_smooth
- edge_on
- spiral

Return the answer in exactly this format:
label: <one_class_name>
reason: <short explanation>

Do not return anything else.
"""

# Funkcia načíta obrázok a prevedie ho do Base64, aby sa dal poslať cez API ako obrazový vstup.
def encode_image_to_base64(image_path: Path) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def main():
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Neexistuje súbor: {LABELS_PATH}")

    df = pd.read_csv(LABELS_PATH)

    if len(df) == 0:
        raise ValueError("pilot1_labels.csv je prázdny.")

    row = df.iloc[0]
    image_name = row["image_name"]
    true_label = row["label"]

    image_path = IMAGES_DIR / true_label / image_name

    if not image_path.exists():
        raise FileNotFoundError(f"Neexistuje obrázok: {image_path}")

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

    print("Testovací obrázok:", image_name)
    print("Skutočná trieda:", true_label)
    print("Cesta k obrázku:", image_path)

    # Pošlem požiadavku na OpenRouter a čakám na odpoveď modelu.
    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=120
    )

    print("HTTP status:", response.status_code)
    print("Response text:")
    print(response.text)

    if response.status_code != 200:
        raise RuntimeError(f"OpenRouter request zlyhal. HTTP status: {response.status_code}")

    # Z úspešnej odpovede vyberiem text, ktorý vygeneroval model.
    data = response.json()
    raw_output = data["choices"][0]["message"]["content"]

    print("\n--- VÝSTUP MODELU ---")
    print(raw_output)


if __name__ == "__main__":
    main()