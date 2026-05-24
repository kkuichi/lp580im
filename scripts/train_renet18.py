from pathlib import Path
import copy
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights

# Tento skript som použila na tréning referenčného CNN modelu ResNet18 na pripravenom datasete.

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data_processed" / "split_dataset"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 0.001
IMAGE_SIZE = 224
RANDOM_SEED = 42

# Nastavím seed, aby bol tréning čo najviac reprodukovateľný.
torch.manual_seed(RANDOM_SEED)

# Ak je dostupná grafická karta, použije sa CUDA, inak sa model spustí na CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Použité zariadenie:", device)


# TRANSFORMÁCIE
# Transformácie pre tréning obsahujú aj jednoduchú augmentáciu cez horizontálne preklopenie.
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Validačné a testovacie obrázky upravujem rovnako, ale bez náhodnej augmentácie.
val_test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# DATASETY
# Dataset načítavam cez ImageFolder, preto musia byť obrázky uložené v priečinkoch podľa tried.
train_dataset = datasets.ImageFolder(DATA_DIR / "train", transform=train_transform)
val_dataset = datasets.ImageFolder(DATA_DIR / "val", transform=val_test_transform)
test_dataset = datasets.ImageFolder(DATA_DIR / "test", transform=val_test_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

class_names = train_dataset.classes
num_classes = len(class_names)

print("Triedy:", class_names)
print("Počet tried:", num_classes)
print("Train:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Test:", len(test_dataset))


# MODEL
# Načítam predtrénovaný ResNet18, aby som využila už naučené všeobecné obrazové príznaky.
model = models.resnet18(weights=ResNet18_Weights.DEFAULT)

# nahradenie poslednej vrstvy na 4 triedy
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, num_classes)

model = model.to(device)


# LOSS A OPTIMIZER
# Pre viactriednu klasifikáciu používam CrossEntropyLoss a optimalizátor Adam.
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


# Funkcia spracuje jednu epochu modelu. Ak dostane optimizer, model trénuje, inak ho iba vyhodnocuje.
def run_epoch(model, loader, criterion, optimizer=None):
    if optimizer is None:
        model.eval()
    else:
        model.train()

    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if optimizer is not None:
            optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        if optimizer is not None:
            loss.backward()
            optimizer.step()

        _, preds = torch.max(outputs, 1)

        running_loss += loss.item() * images.size(0)
        running_correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_correct / total

    return epoch_loss, epoch_acc


# TRÉNING
# Počas tréningu si odkladám najlepší model podľa validačnej presnosti.
best_model_wts = copy.deepcopy(model.state_dict())
best_val_acc = 0.0

history = []

start_time = time.time()

# Spustím tréning.
for epoch in range(NUM_EPOCHS):
    print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")

    train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
    val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer=None)

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "val_loss": val_loss,
        "val_acc": val_acc,
    })

    print(f"Train loss: {train_loss:.4f} | Train acc: {train_acc:.4f}")
    print(f"Val   loss: {val_loss:.4f} | Val   acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        # Počas tréningu si odkladám najlepší model podľa validačnej presnosti.
        best_model_wts = copy.deepcopy(model.state_dict())
        torch.save(best_model_wts, OUTPUT_DIR / "best_resnet18_weights.pth")
        print("Uložený nový najlepší model.")

elapsed = time.time() - start_time
print(f"\nTréning hotový za {elapsed / 60:.2f} min.")

# Po tréningu vrátim do modelu najlepšie uložené váhy.
model.load_state_dict(best_model_wts)

# Uložím aj celý model, aby sa dal neskôr načítať bez opätovného tréningu.
torch.save(model, OUTPUT_DIR / "best_resnet18_model_full.pth")

# uloženie histórie tréningu
history_path = OUTPUT_DIR / "resnet18_training_history.csv"
with open(history_path, "w", encoding="utf-8") as f:
    f.write("epoch,train_loss,train_acc,val_loss,val_acc\n")
    for row in history:
        f.write(f"{row['epoch']},{row['train_loss']},{row['train_acc']},{row['val_loss']},{row['val_acc']}\n")


classes_path = OUTPUT_DIR / "class_names.txt"
with open(classes_path, "w", encoding="utf-8") as f:
    for class_name in class_names:
        f.write(class_name + "\n")

print("\nNajlepšia validačná presnosť:", round(best_val_acc, 4))
print("Uložené súbory:")
print(OUTPUT_DIR / "best_resnet18_weights.pth")
print(OUTPUT_DIR / "best_resnet18_model_full.pth")
print(history_path)
print(classes_path)