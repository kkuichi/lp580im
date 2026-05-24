from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Tento skript som použila na vytvorenie grafov tréningovej histórie modelu ResNet18.

BASE_DIR = Path(__file__).resolve().parent.parent
csv_path = BASE_DIR / "outputs" / "resnet18_training_history.csv"

loss_output_path = BASE_DIR / "outputs" / "resnet18_loss_curve.png"
acc_output_path = BASE_DIR / "outputs" / "resnet18_accuracy_curve.png"

df = pd.read_csv(csv_path)


# Prvý graf zobrazuje vývoj tréningovej a validačnej straty.
plt.figure(figsize=(8, 5))
plt.plot(df["epoch"], df["train_loss"], marker="o", label="Train loss")
plt.plot(df["epoch"], df["val_loss"], marker="o", label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Priebeh tréningovej a validačnej straty modelu ResNet18")
plt.xticks(df["epoch"])
plt.legend()
plt.tight_layout()
plt.savefig(loss_output_path, dpi=300)
plt.close()

# Druhý graf zobrazuje vývoj tréningovej a validačnej presnosti.

plt.figure(figsize=(8, 5))
plt.plot(df["epoch"], df["train_acc"], marker="o", label="Train accuracy")
plt.plot(df["epoch"], df["val_acc"], marker="o", label="Validation accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Priebeh tréningovej a validačnej presnosti modelu ResNet18")
plt.xticks(df["epoch"])
plt.legend()
plt.tight_layout()
plt.savefig(acc_output_path, dpi=300)
plt.close()

print("Uložené grafy:")
print(loss_output_path)
print(acc_output_path)