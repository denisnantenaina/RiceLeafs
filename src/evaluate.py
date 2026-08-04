"""
====================================================
Evaluation du modèle
Détection des maladies du riz
====================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from preprocess import load_dataset


# ====================================================
# Création du dossier résultats
# ====================================================

RESULTS_DIR = "../results"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ====================================================
# Chargement du modèle
# ====================================================

print("\n======================================")
print("Chargement du modèle...")
print("======================================\n")

MODEL_PATH = "../models/rice_model.keras"

model = load_model(MODEL_PATH)

print("Modèle chargé avec succès !")


# ====================================================
# Chargement du dataset
# ====================================================

train_generator, validation_generator, test_generator = load_dataset()


# ====================================================
# Prédictions
# ====================================================

print("\nPrédictions en cours...\n")

predictions = model.predict(test_generator, verbose=1)

predicted_classes = np.argmax(predictions, axis=1)

true_classes = test_generator.classes

class_names = list(test_generator.class_indices.keys())


# ====================================================
# Métriques
# ====================================================

accuracy = accuracy_score(true_classes, predicted_classes)

precision = precision_score(
    true_classes,
    predicted_classes,
    average="weighted"
)

recall = recall_score(
    true_classes,
    predicted_classes,
    average="weighted"
)

f1 = f1_score(
    true_classes,
    predicted_classes,
    average="weighted"
)


print("\n======================================")
print("Résultats")
print("======================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-score  : {f1:.4f}")


# ====================================================
# Rapport de classification
# ====================================================

report = classification_report(
    true_classes,
    predicted_classes,
    target_names=class_names
)

print("\n======================================")
print("Classification Report")
print("======================================\n")

print(report)


with open(
    "../results/classification_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(report)


# ====================================================
# Matrice de confusion
# ====================================================

cm = confusion_matrix(
    true_classes,
    predicted_classes
)


plt.figure(figsize=(8, 7))

sns.heatmap(
    cm,
    annot=True,
    cmap="Blues",
    fmt="d",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Classe prédite")
plt.ylabel("Classe réelle")
plt.title("Matrice de confusion")

plt.tight_layout()

plt.savefig("../results/confusion_matrix.png")

plt.show()


# ====================================================
# Sauvegarde des métriques
# ====================================================

with open(
    "../results/metrics.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(f"Accuracy  : {accuracy:.4f}\n")
    file.write(f"Precision : {precision:.4f}\n")
    file.write(f"Recall    : {recall:.4f}\n")
    file.write(f"F1-score  : {f1:.4f}\n")


print("\n======================================")
print("Evaluation terminée !")
print("======================================")

print("\nFichiers générés :")

print("✔ results/classification_report.txt")
print("✔ results/confusion_matrix.png")
print("✔ results/metrics.txt")