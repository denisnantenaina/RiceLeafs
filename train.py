"""
train.py
========

Projet : Détection des maladies du riz par vision artificielle
Groupe  : (à compléter)

Ce script entraîne un modèle de classification d'images (4 classes :
BrownSpot, Healthy, Hispa, LeafBlast) en s'appuyant sur l'apprentissage par
transfert (transfer learning) à partir de MobileNetV2, pré-entraîné sur
ImageNet.

Jeu de données attendu (voir README.md pour la documentation complète) :

    RiceLeafs/
    ├── train/
    │   ├── BrownSpot/
    │   ├── Healthy/
    │   ├── Hispa/
    │   └── LeafBlast/
    └── validation/
        ├── BrownSpot/
        ├── Healthy/
        ├── Hispa/
        └── LeafBlast/

Utilisation :
    python train.py --data_dir "A:/Emit M1/RNA/RiceLeafs" --epochs 25

Sorties produites (dans --output_dir, par défaut "outputs/") :
    - best_model.keras            : meilleur modèle (selon val_accuracy)
    - training_curves.png         : courbes accuracy / loss (train vs val)
    - confusion_matrix.png        : matrice de confusion sur le jeu de validation
    - classification_report.txt   : precision / recall / f1-score par classe
    - metrics_summary.csv         : résumé chiffré des métriques globales
"""

import os
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")  # backend sans affichage, utile en environnement serveur / CI
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# --------------------------------------------------------------------------- #
# 1. Arguments en ligne de commande
# --------------------------------------------------------------------------- #
def parse_args():
    parser = argparse.ArgumentParser(
        description="Entraînement d'un modèle CNN pour la détection des maladies du riz."
    )
    parser.add_argument(
        "--data_dir", type=str, required=True,
        help="Chemin vers le dossier RiceLeafs (contenant train/ et validation/)."
    )
    parser.add_argument("--output_dir", type=str, default="outputs",
                         help="Dossier où sauvegarder le modèle et les résultats.")
    parser.add_argument("--img_size", type=int, default=224,
                         help="Taille (carrée) des images en entrée du réseau.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--fine_tune_epochs", type=int, default=10,
                         help="Nombre d'époques supplémentaires pour le fine-tuning.")
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--fine_tune_lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# 2. Chargement des données avec augmentation
# --------------------------------------------------------------------------- #
def build_generators(data_dir, img_size, batch_size, seed):
    """Crée les générateurs d'images pour l'entraînement et la validation.

    L'augmentation de données (rotation, zoom, flips, etc.) est appliquée
    uniquement sur le jeu d'entraînement afin de réduire le sur-apprentissage
    et d'améliorer la généralisation du modèle.
    """
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=(0.8, 1.2),
        fill_mode="nearest",
    )
    # Pour la validation : seulement une mise à l'échelle, pas d'augmentation.
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "validation")

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=seed,
    )
    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,  # important : ne pas mélanger pour que les prédictions
                        # correspondent bien aux vraies étiquettes lors de l'évaluation
    )
    return train_gen, val_gen


# --------------------------------------------------------------------------- #
# 3. Construction du modèle (transfer learning MobileNetV2)
# --------------------------------------------------------------------------- #
def build_model(num_classes, img_size):
    base_model = MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # on gèle le backbone pour la 1ère phase d'entraînement

    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    return model, base_model


# --------------------------------------------------------------------------- #
# 4. Entraînement (2 phases : tête seule, puis fine-tuning du backbone)
# --------------------------------------------------------------------------- #
def train(args):
    os.makedirs(args.output_dir, exist_ok=True)
    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    train_gen, val_gen = build_generators(
        args.data_dir, args.img_size, args.batch_size, args.seed
    )
    class_indices = train_gen.class_indices  # ex: {'BrownSpot':0, 'Healthy':1, ...}
    class_names = sorted(class_indices, key=class_indices.get)
    num_classes = len(class_names)
    print(f"Classes détectées : {class_names}")

    model, base_model = build_model(num_classes, args.img_size)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    checkpoint_path = os.path.join(args.output_dir, "best_model.keras")
    callbacks = [
        ModelCheckpoint(checkpoint_path, monitor="val_accuracy",
                         save_best_only=True, mode="max", verbose=1),
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]

    # ---- Phase 1 : entraînement de la tête de classification uniquement ----
    print("\n=== Phase 1 : entraînement de la tête (backbone gelé) ===")
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    # ---- Phase 2 : fine-tuning du backbone (dernières couches dégelées) ----
    print("\n=== Phase 2 : fine-tuning du backbone MobileNetV2 ===")
    base_model.trainable = True
    # On ne dégèle que la seconde moitié du réseau pour limiter le sur-apprentissage
    # et conserver les features génériques bas-niveau apprises sur ImageNet.
    fine_tune_at = len(base_model.layers) // 2
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.fine_tune_lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.fine_tune_epochs,
        callbacks=callbacks,
    )

    # Fusion des historiques pour le tracé des courbes
    history = {
        "accuracy": history1.history["accuracy"] + history2.history["accuracy"],
        "val_accuracy": history1.history["val_accuracy"] + history2.history["val_accuracy"],
        "loss": history1.history["loss"] + history2.history["loss"],
        "val_loss": history1.history["val_loss"] + history2.history["val_loss"],
    }

    # Sauvegarde du modèle final (au cas où meilleur que le checkpoint intermédiaire)
    final_model_path = os.path.join(args.output_dir, "final_model.keras")
    model.save(final_model_path)

    with open(os.path.join(args.output_dir, "class_indices.json"), "w") as f:
        json.dump(class_indices, f, indent=2, ensure_ascii=False)

    plot_training_curves(history, args.output_dir)
    evaluate(model, val_gen, class_names, args.output_dir)

    print(f"\nEntraînement terminé. Résultats et modèle sauvegardés dans : {args.output_dir}")


# --------------------------------------------------------------------------- #
# 5. Courbes d'entraînement
# --------------------------------------------------------------------------- #
def plot_training_curves(history, output_dir):
    epochs_range = range(1, len(history["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs_range, history["accuracy"], label="Entraînement")
    axes[0].plot(epochs_range, history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy par époque")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(epochs_range, history["loss"], label="Entraînement")
    axes[1].plot(epochs_range, history["val_loss"], label="Validation")
    axes[1].set_title("Loss par époque")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    out_path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Courbes d'entraînement sauvegardées : {out_path}")


# --------------------------------------------------------------------------- #
# 6. Évaluation : accuracy, precision, recall, f1-score, matrice de confusion
# --------------------------------------------------------------------------- #
def evaluate(model, val_gen, class_names, output_dir):
    val_gen.reset()
    y_true = val_gen.classes
    y_pred_probs = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    acc = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print("\n=== Résultats sur le jeu de validation ===")
    print(f"Accuracy          : {acc:.4f}")
    print(f"Precision (macro) : {precision_macro:.4f}")
    print(f"Recall (macro)    : {recall_macro:.4f}")
    print(f"F1-score (macro)  : {f1_macro:.4f}")

    # Rapport détaillé par classe
    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    report_path = os.path.join(output_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Rapport de classification — Détection des maladies du riz\n")
        f.write("=" * 60 + "\n\n")
        f.write(report)
    print(f"Rapport de classification sauvegardé : {report_path}")

    # Résumé des métriques globales en CSV (utile pour le rapport final)
    summary = pd.DataFrame([{
        "accuracy": acc,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
    }])
    summary_path = os.path.join(output_dir, "metrics_summary.csv")
    summary.to_csv(summary_path, index=False)

    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title("Matrice de confusion — jeu de validation")
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"Matrice de confusion sauvegardée : {cm_path}")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    args = parse_args()
    train(args)