from pathlib import Path
import matplotlib.pyplot as plt

# Tento skript som použila na vytvorenie grafu vývoja presnosti Gemma 3 4B počas pilotných behov.

BASE_DIR = Path(__file__).resolve().parent.parent
output_path = BASE_DIR / "outputs" / "gemma_pilot_accuracy.png"

pilot_names = ["Pilot 1", "Pilot 2", "Pilot 3", "Pilot 4", "Pilot 5(prompt4)", "Pilot 5(prompt3)"]
accuracies = [0.60, 0.45, 0.65, 0.53, 0.53, 0.56]

# Vykreslím jednoduchý čiarový graf, aby bolo vidieť zmeny po úpravách promptu.
plt.figure(figsize=(8, 5))
plt.plot(pilot_names, accuracies, marker="o")
plt.xlabel("Pilotný beh")
plt.ylabel("Accuracy")
plt.title("Vývoj presnosti modelu Gemma 3 4B pri úprave promptu")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.close()


print("Graf uložený do:", output_path)