# Využitie LLM modelov v spracovaní astronomických dát

Tento repozitár obsahuje zdrojový kód k praktickej časti bakalárskej práce zameranej na klasifikáciu morfologických typov galaxií. Experiment porovnáva klasický konvolučný neurónový model **ResNet18** s multimodálnym modelom **Gemma 3 4B** použitým bez dodatočného dotrénovania.

Dáta sú odvodené z dátovej množiny **Galaxy Zoo – The Galaxy Challenge**. Pôvodné pravdepodobnostné anotácie boli upravené na štvortriednu klasifikačnú úlohu s triedami:

- `round_smooth`
- `inbetween_smooth`
- `edge_on`
- `spiral`

Cieľom kódu je pripraviť experimentálnu dátovú množinu, natrénovať a vyhodnotiť model ResNet18, otestovať model Gemma 3 4B prostredníctvom OpenRouter API a porovnať výsledky oboch prístupov.

## Obsah repozitára


```text
project_root/
├── README.md
├── requirements.txt
├── .gitignore
└── scripts/
    ├── build_4class_labels.py
    ├── copy_selected_images.py
    ├── split_dataset.py
    ├── create_split_folders.py
    ├── check_dataset_images.py
    ├── train_renet18.py
    ├── evaluate_resnet18.py
    ├── run_gemma4b_full_test_final.py
    └── ...
```

Veľké dátové súbory, obrázky, výstupy experimentov a API kľúče nie sú súčasťou repozitára. Repozitár obsahuje najmä skripty a dokumentáciu potrebnú na pochopenie a opätovné spustenie experimentu.

## Očakávaná pracovná štruktúra dát

Skripty predpokladajú nasledovnú štruktúru priečinkov počas lokálneho spúšťania:

```text
project_root/
├── scripts/
├── data_raw/
│   ├── training_solutions_rev1.csv
│   └── images_training_rev1/
├── data_processed/
│   ├── selected_images/
│   ├── split_dataset/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── pilot_dataset/
├── labels/
└── outputs/
```


## Použité technológie

Projekt je implementovaný v jazyku **Python**. Hlavné použité knižnice sú:

- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `Pillow`
- `torch`
- `torchvision`
- `requests`
- `tqdm`

Odporúčané je použiť samostatné virtuálne prostredie:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Pri knižniciach `torch` a `torchvision` je vhodné zvoliť verziu podľa dostupného prostredia, teda CPU alebo CUDA.

## Príprava dát

Najprv je potrebné mať v priečinku `data_raw/` pôvodný súbor `training_solutions_rev1.csv` a obrázky z Galaxy Zoo v priečinku `images_training_rev1/`.

Príprava dát sa spúšťa v tomto poradí:

```bash
python scripts/build_4class_labels.py
python scripts/copy_selected_images.py
python scripts/split_dataset.py
python scripts/create_split_folders.py
python scripts/check_dataset_images.py
```

Význam hlavných skriptov:

| Skript | Úloha |
|---|---|
| `build_4class_labels.py` | vytvorí finálne štvortriedne označenia z pôvodných pravdepodobnostných anotácií Galaxy Zoo |
| `copy_selected_images.py` | skopíruje iba obrázky, ktoré patria do výslednej štvortriednej množiny |
| `split_dataset.py` | rozdelí dáta na tréningovú, validačnú a testovaciu množinu v pomere približne 80 : 10 : 10 |
| `create_split_folders.py` | vytvorí priečinkovú štruktúru vhodnú pre `ImageFolder` podľa tried |
| `check_dataset_images.py` | skontroluje počty obrázkov, rozmery, farebný mód a poškodené súbory |

## Pravidlá odvodenia cieľových tried

Pôvodná dátová množina Galaxy Zoo neobsahuje jednu pevnú triedu pre každý obrázok, ale pravdepodobnostné odpovede z rozhodovacieho stromu. Pre potreby experimentu boli vybrané štyri cieľové triedy a k nim zodpovedajúce stĺpce z pôvodného súboru `training_solutions_rev1.csv`:

| Finálna trieda | Použitý stĺpec |
|---|---|
| `round_smooth` | `Class7.1` |
| `inbetween_smooth` | `Class7.2` |
| `edge_on` | `Class2.1` |
| `spiral` | `Class4.1` |

Vzorka bola zaradená do výslednej dátovej množiny iba vtedy, ak práve jedna z týchto štyroch hodnôt dosiahla alebo prekročila prah istoty `0.8`. Ak prah neprekročila žiadna trieda alebo ho prekročilo viacero tried naraz, vzorka bola vyradená ako nejednoznačná.

Výsledkom bola štvortriedna experimentálna dátová množina s 8 505 obrázkami.

## Tréning a vyhodnotenie modelu ResNet18

Model ResNet18 slúži ako referenčný CNN model. Používa predtrénované váhy z `torchvision`, pričom posledná vrstva je upravená na výstup pre štyri triedy.

Spustenie tréningu:

```bash
python scripts/train_renet18.py
```

Dôležité nastavenia:

- veľkosť obrázka: `224 × 224`
- batch size: `32`
- počet epoch: `10`
- learning rate: `0.001`
- optimizer: `Adam`
- loss funkcia: `CrossEntropyLoss`
- random seed: `42`

Výstupy tréningu sa ukladajú do priečinka `outputs/`, najmä:

- `best_resnet18_weights.pth`
- `best_resnet18_model_full.pth`
- `resnet18_training_history.csv`
- `class_names.txt`

Finálne vyhodnotenie na testovacej množine:

```bash
python scripts/evaluate_resnet18.py
```

Grafy priebehu tréningu:

```bash
python scripts/plots_resnet18_training_history.py
```

## Testovanie modelu Gemma 3 4B

Model Gemma 3 4B je volaný cez **OpenRouter API**. API kľúč sa nesmie ukladať priamo do kódu ani commitovať do repozitára. Skripty ho načítavajú z environment variable:

```bash
set OPENROUTER_API_KEY=vas_api_kluc
```

Použitý model:

```text
google/gemma-3-4b-it
```

Gemma 3 4B bola použitá bez dotrénovania. Každý obrázok sa prevedie do Base64 a odošle sa spolu s textovou inštrukciou. Model má vrátiť odpoveď vo formáte:

```text
label: <one_class_name>
reason: <short explanation based only on visible features>
```

Použité technické nastavenia:

- `temperature = 0`
- timeout požiadavky: `120` sekúnd
- trieda sa parsuje z riadka začínajúceho výrazom `label:`

## Pilotné behy Gemma 3 4B

Pilotné behy slúžili na postupné ladenie textovej inštrukcie. Boli vytvorené z tréningovej časti dátovej množiny, aby testovacia množina zostala nezávislá od procesu ladenia promptu.

Príprava pilotných množín:

```bash
python scripts/create_pilot_splits.py
python scripts/copy_pilot_images.py
python scripts/create_pilot5_split.py
python scripts/copy_pilot5_images.py
```

Spustenie pilotných testov:

```bash
python scripts/pilot1_gemma4b_5_images_fixed.py
python scripts/pilot2_gemma4b_20_images_fixed.py
python scripts/pilot3_gemma4b_20_images_fixed.py
python scripts/pilot4_gemma4b_100_images_fixed.py
python scripts/pilot5_gemma4b_100_images_fixed.py
python scripts/pilot5_gemma4b_100_images_prompt3_baseline.py
```

Pomocné skripty:

- `analyze_pilot4_results.py` – vyhodnotenie štvrtého pilotného behu,
- `plots_gemma_pilot_accuracy.py` – graf vývoja úspešnosti v pilotných behoch,
- `test_gemma4b_one_pilot_image.py` – technická kontrola jedného API volania.

## Finálny test Gemma 3 4B

Finálne testovanie na testovacej množine sa spúšťa skriptom:

```bash
python scripts/run_gemma4b_full_test_final.py
```

Ak niektoré odpovede zlyhajú alebo sa nepodarí vyparsovať platnú triedu, problémové vzorky je možné opätovne spracovať:

```bash
python scripts/rerun_gemma4b_missing_final.py
python scripts/merge_gemma4b_final_results.py
```

Vyhodnotenie finálnych výsledkov:

```bash
python scripts/evaluate_gemma4b_full_test_final.py
```

Výstupy zahŕňajú hlavné metriky, klasifikačný report a kontingenčnú maticu.

## Porovnanie modelov

Finálne porovnanie ResNet18 a Gemma 3 4B vytvára skript:

```bash
python scripts/create_final_model_comparison.py
```

Skript vytvorí tabuľky a graf porovnania F1-skóre podľa tried:

- `model_comparison_main_metrics_final.csv`
- `model_comparison_class_metrics_final.csv`
- `model_comparison_f1_by_class_final.csv`
- `model_comparison_f1_by_class_final.png`

V experimente dosiahol ResNet18 vyššiu klasifikačnú úspešnosť ako Gemma 3 4B. Gemma 3 4B však okrem triedy generovala aj krátke textové zdôvodnenie, ktoré bolo v práci použité iba ako doplnkový kvalitatívny výstup.

## Odporúčané poradie spustenia

```bash
# 1. Príprava dát
python scripts/build_4class_labels.py
python scripts/copy_selected_images.py
python scripts/split_dataset.py
python scripts/create_split_folders.py
python scripts/check_dataset_images.py

# 2. ResNet18
python scripts/train_renet18.py
python scripts/evaluate_resnet18.py
python scripts/plots_resnet18_training_history.py

# 3. Pilotné testy Gemma 3 4B
python scripts/create_pilot_splits.py
python scripts/copy_pilot_images.py
python scripts/create_pilot5_split.py
python scripts/copy_pilot5_images.py
python scripts/pilot1_gemma4b_5_images_fixed.py
python scripts/pilot2_gemma4b_20_images_fixed.py
python scripts/pilot3_gemma4b_20_images_fixed.py
python scripts/pilot4_gemma4b_100_images_fixed.py
python scripts/pilot5_gemma4b_100_images_fixed.py
python scripts/pilot5_gemma4b_100_images_prompt3_baseline.py

# 4. Finálny test Gemma 3 4B
python scripts/run_gemma4b_full_test_final.py
python scripts/rerun_gemma4b_missing_final.py
python scripts/merge_gemma4b_final_results.py
python scripts/evaluate_gemma4b_full_test_final.py

# 5. Porovnanie modelov
python scripts/create_final_model_comparison.py
```

Niektoré pomocné skripty boli použité iba na tvorbu tabuliek alebo kontrolných výstupov do bakalárskej práce, napríklad `example_tab1.py`, `example_tab2.py` a `inspect_training_labels.py`.

## Poznámky k reprodukovateľnosti

- Testovacia množina sa používa až pri finálnom vyhodnotení.
- Pilotné behy Gemma 3 4B sú vytvorené z tréningovej časti, aby neovplyvnili nezávislosť testu.
- Skripty používajú relatívne cesty odvodené od koreňového priečinka projektu.
- Výsledky volaní Gemma 3 4B môžu závisieť od dostupnosti API a aktuálneho správania modelu cez OpenRouter.


## Autor

Laura Popaďáková  
Bakalárska práca: *Využitie LLM modelov v spracovaní astronomických dát*  
Technická univerzita v Košiciach, Fakulta elektrotechniky a informatiky
