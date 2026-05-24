from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Tento skript som použila na finálne vyhodnotenie natrénovaného modelu ResNet18 na testovacej množine.
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data_processed" / "split_dataset"
OUTPUT_DIR = BASE_DIR / "outputs"

WEIGHTS_PATH = OUTPUT_DIR / "best_resnet18_weights.pth"
CLASS_NAMES_PATH = OUTPUT_DIR / "class_names.txt"

BATCH_SIZE = 32
IMAGE_SIZE = 224
LABEL_ORDER = ["round_smooth", "inbetween_smooth", "edge_on", "spiral"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Použité zariadenie:", device)


# TRANSFORMÁCIE
# Testovacie obrázky upravím rovnako ako pri validácii počas tréningu.
test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# DATASET
# Načítam testovaciu množinu z priečinkovej štruktúry podľa tried.
test_dataset = datasets.ImageFolder(DATA_DIR / "test", transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

class_names = test_dataset.classes
num_classes = len(class_names)

print("Triedy načítané z ImageFolder:", class_names)
print("Počet testovacích obrázkov:", len(test_dataset))

LABEL_ORDER = ["round_smooth", "inbetween_smooth", "edge_on", "spiral"]

# Vytvorím mapovanie názvov tried na indexy, aby mala konfúzna matica správne poradie.
label_to_index = {label: idx for idx, label in enumerate(class_names)}
ordered_label_indices = [label_to_index[label] for label in LABEL_ORDER]

print("Použité poradie tried pre vyhodnotenie:", LABEL_ORDER)
print("Zodpovedajúce indexy:", ordered_label_indices)


# MODEL
# Model vytvorím rovnako ako pri tréningu a potom doň načítam uložené váhy.
model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, num_classes)

model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
model = model.to(device)
model.eval()

# PREDIKCIE
# Do týchto zoznamov ukladám skutočné triedy, predikcie a cesty k obrázkom.
all_labels = []
all_preds = []
all_paths = []

# Pri testovaní už nepočítam gradienty, pretože model iba vyhodnocujem.
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())


all_paths = [path for path, _ in test_dataset.samples]


# METRIKY
# Po získaní predikcií vypočítam hlavné metriky klasifikácie.
accuracy = accuracy_score(all_labels, all_preds)

precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
    all_labels, all_preds, average="macro", zero_division=0
)

precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
    all_labels, all_preds, average="weighted", zero_division=0
)

print("\n=== TEST VÝSLEDKY ===")
print(f"Accuracy:           {accuracy:.4f}")
print(f"Precision (macro):  {precision_macro:.4f}")
print(f"Recall (macro):     {recall_macro:.4f}")
print(f"F1-score (macro):   {f1_macro:.4f}")
print(f"Precision (weighted): {precision_weighted:.4f}")
print(f"Recall (weighted):    {recall_weighted:.4f}")
print(f"F1-score (weighted):  {f1_weighted:.4f}")

print("\n=== CLASSIFICATION REPORT ===")
report_text = classification_report(
    all_labels,
    all_preds,
    labels=ordered_label_indices,
    target_names=LABEL_ORDER,
    digits=4,
    zero_division=0
)
print(report_text)


report_path = OUTPUT_DIR / "resnet18_test_report.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("=== TEST VÝSLEDKY ===\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Precision (macro): {precision_macro:.4f}\n")
    f.write(f"Recall (macro): {recall_macro:.4f}\n")
    f.write(f"F1-score (macro): {f1_macro:.4f}\n")
    f.write(f"Precision (weighted): {precision_weighted:.4f}\n")
    f.write(f"Recall (weighted): {recall_weighted:.4f}\n")
    f.write(f"F1-score (weighted): {f1_weighted:.4f}\n\n")
    f.write("=== CLASSIFICATION REPORT ===\n")
    f.write(report_text)

# Uložím aj predikcie po jednotlivých obrázkoch, aby sa dali spätne skontrolovať chyby.
predictions_df = pd.DataFrame({
    "image_path": all_paths,
    "true_label_index": all_labels,
    "pred_label_index": all_preds,
    "true_label": [class_names[i] for i in all_labels],
    "pred_label": [class_names[i] for i in all_preds],
})

predictions_csv_path = OUTPUT_DIR / "resnet18_test_predictions.csv"
predictions_df.to_csv(predictions_csv_path, index=False)

# Konfúzna matica ukáže, ktoré triedy si model najčastejšie zamieňal.
cm = confusion_matrix(all_labels, all_preds, labels=ordered_label_indices)

cm_df = pd.DataFrame(cm, index=LABEL_ORDER, columns=LABEL_ORDER)
cm_csv_path = OUTPUT_DIR / "resnet18_confusion_matrix.csv"
cm_df.to_csv(cm_csv_path)


fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cm, cmap="Blues")

ax.set_xticks(np.arange(len(LABEL_ORDER)))
ax.set_yticks(np.arange(len(LABEL_ORDER)))
ax.set_xticklabels(LABEL_ORDER, rotation=45, ha="right")
ax.set_yticklabels(LABEL_ORDER)

ax.set_xlabel("Predikovaná trieda")
ax.set_ylabel("Skutočná trieda")
ax.set_title("Confusion Matrix - ResNet18")

for i in range(len(class_names)):
    for j in range(len(class_names)):
        ax.text(j, i, cm[i, j], ha="center", va="center")

fig.colorbar(im)
plt.tight_layout()

cm_png_path = OUTPUT_DIR / "resnet18_confusion_matrix.png"
plt.savefig(cm_png_path, dpi=300, bbox_inches="tight")
plt.close()

# VÝPIS-------------------------------------------------

print("\nUložené súbory:")
print(report_path)
print(predictions_csv_path)
print(cm_csv_path)
print(cm_png_path)