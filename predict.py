"""
predict.py
==========

Projet : Détection des maladies du riz par vision artificielle

Script de démonstration / inférence : charge le modèle entraîné
(outputs/best_model.keras par défaut) et prédit la classe d'une image
unique ou de toutes les images d'un dossier.

Utilisation :
    # Une seule image, avec affichage du résultat
    python predict.py --image "chemin/vers/feuille.jpg"

    # Toutes les images d'un dossier, export des résultats en CSV
    python predict.py --folder "chemin/vers/dossier_images" --csv_out predictions.csv

    # Préciser un autre modèle / autre mapping de classes
    python predict.py --image feuille.jpg --model outputs/final_model.keras \
                       --class_indices outputs/class_indices.json
"""

import os
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import tensorflow as tf


# --------------------------------------------------------------------------- #
def parse_args():
    parser = argparse.ArgumentParser(
        description="Prédiction de la maladie d'une feuille de riz à partir d'une image."
    )
    parser.add_argument("--image", type=str, default=None,
                         help="Chemin vers une image unique à classer.")
    parser.add_argument("--folder", type=str, default=None,
                         help="Chemin vers un dossier d'images à classer en lot.")
    parser.add_argument("--model", type=str, default="outputs/best_model.keras",
                         help="Chemin vers le modèle entraîné (.keras).")
    parser.add_argument("--class_indices", type=str, default="outputs/class_indices.json",
                         help="Fichier JSON associant chaque classe à un indice.")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--csv_out", type=str, default=None,
                         help="Si fourni (mode --folder), exporte les prédictions dans ce CSV.")
    parser.add_argument("--show", action="store_true",
                         help="Affiche l'image annotée avec la prédiction (sauvegardée en PNG).")
    return parser.parse_args()


# --------------------------------------------------------------------------- #
def load_class_names(class_indices_path):
    with open(class_indices_path, "r", encoding="utf-8") as f:
        class_indices = json.load(f)
    # class_indices : {"BrownSpot": 0, "Healthy": 1, ...} -> on inverse pour indexer par id
    return [name for name, _ in sorted(class_indices.items(), key=lambda kv: kv[1])]


def preprocess_image(path, img_size):
    img = Image.open(path).convert("RGB").resize((img_size, img_size))
    arr = np.asarray(img) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_single(model, class_names, image_path, img_size, show=False):
    arr = preprocess_image(image_path, img_size)
    probs = model.predict(arr, verbose=0)[0]
    top_idx = int(np.argmax(probs))
    result = {
        "image": os.path.basename(image_path),
        "predicted_class": class_names[top_idx],
        "confidence": float(probs[top_idx]),
    }
    # Probabilités détaillées pour chaque classe (utile pour l'analyse)
    for i, name in enumerate(class_names):
        result[f"prob_{name}"] = float(probs[i])

    print(f"{result['image']:30s} -> {result['predicted_class']:12s} "
          f"(confiance : {result['confidence']*100:.1f}%)")

    if show:
        img = Image.open(image_path).convert("RGB")
        fig, ax = plt.subplots()
        ax.imshow(img)
        ax.set_title(f"Prédiction : {result['predicted_class']} "
                     f"({result['confidence']*100:.1f}%)")
        ax.axis("off")
        out_path = os.path.splitext(image_path)[0] + "_prediction.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Image annotée sauvegardée : {out_path}")

    return result


def predict_folder(model, class_names, folder_path, img_size):
    valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
    files = [f for f in sorted(os.listdir(folder_path)) if f.lower().endswith(valid_ext)]
    if not files:
        print(f"Aucune image trouvée dans {folder_path}")
        return []

    results = []
    for fname in files:
        fpath = os.path.join(folder_path, fname)
        results.append(predict_single(model, class_names, fpath, img_size, show=False))
    return results


# --------------------------------------------------------------------------- #
def main():
    args = parse_args()

    if args.image is None and args.folder is None:
        raise ValueError("Veuillez fournir --image ou --folder.")

    print(f"Chargement du modèle : {args.model}")
    model = tf.keras.models.load_model(args.model)
    class_names = load_class_names(args.class_indices)
    print(f"Classes : {class_names}")

    if args.image:
        predict_single(model, class_names, args.image, args.img_size, show=args.show)

    if args.folder:
        results = predict_folder(model, class_names, args.folder, args.img_size)
        if args.csv_out:
            pd.DataFrame(results).to_csv(args.csv_out, index=False)
            print(f"Prédictions exportées : {args.csv_out}")


if __name__ == "__main__":
    main()