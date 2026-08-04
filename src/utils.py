"""
=====================================================
Fonctions utilitaires
Projet : Détection des maladies du riz
=====================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt


# =====================================================
# Créer un dossier s'il n'existe pas
# =====================================================

def create_directory(path):
    """
    Crée un dossier s'il n'existe pas.
    """

    if not os.path.exists(path):
        os.makedirs(path)


# =====================================================
# Afficher les courbes d'entraînement
# =====================================================

def plot_training_history(history, save_path=None):
    """
    Affiche les courbes Accuracy et Loss.
    """

    plt.figure(figsize=(12, 5))

    # Accuracy
    plt.subplot(1, 2, 1)

    plt.plot(history.history["accuracy"], label="Train")

    plt.plot(history.history["val_accuracy"], label="Validation")

    plt.title("Accuracy")

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.legend()


    # Loss
    plt.subplot(1, 2, 2)

    plt.plot(history.history["loss"], label="Train")

    plt.plot(history.history["val_loss"], label="Validation")

    plt.title("Loss")

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.legend()

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path)

    plt.show()


# =====================================================
# Afficher les probabilités de prédiction
# =====================================================

def print_prediction(probabilities, classes):
    """
    Affiche les probabilités de chaque classe.
    """

    print("\n========== Probabilités ==========\n")

    for i in range(len(classes)):
        print(f"{classes[i]:20s} : {probabilities[i]*100:.2f}%")

    print()


# =====================================================
# Classe gagnante
# =====================================================

def get_best_prediction(probabilities, classes):
    """
    Retourne la classe ayant la probabilité maximale.
    """

    index = np.argmax(probabilities)

    label = classes[index]

    confidence = probabilities[index] * 100

    return label, confidence


# =====================================================
# Afficher une image
# =====================================================

def show_image(img, title="Image"):
    """
    Affiche une image avec matplotlib.
    """

    plt.figure(figsize=(6, 6))

    plt.imshow(img)

    plt.title(title)

    plt.axis("off")

    plt.show()


# =====================================================
# Sauvegarder un texte
# =====================================================

def save_text(text, filename):
    """
    Sauvegarde une chaîne de caractères dans un fichier.
    """

    with open(filename, "w", encoding="utf-8") as file:
        file.write(text)