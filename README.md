# Détection des maladies des feuilles de riz avec Deep Learning

## Description

Ce projet utilise un réseau de neurones convolutif (CNN) basé sur MobileNetV2 afin de détecter automatiquement les maladies des feuilles de riz à partir d'images.

## Auteur

Denis Nantenaina

Université EMIT

Madagascar

---

## Technologies utilisées

- Python 3.13
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Scikit-learn
- Pillow

---

## Architecture

MobileNetV2

Transfer Learning

Softmax

Dropout

Adam Optimizer

---

## Classes détectées

- Bacterial Blight
- Blast
- Brown Spot
- Healthy
- Tungro

---

## Structure

Projet_Detection_Riz/

dataset/

images/

models/

results/

src/

main.py

README.md

requirements.txt

LICENSE

.gitignore

---

## Installation

Créer un environnement virtuel

```bash
python -m venv venv
```

Activer

Windows

```bash
venv\Scripts\activate
```

Installer

```bash
pip install -r requirements.txt
```

---

## Entraînement

```bash
python src/train.py
```

---

## Évaluation

```bash
python src/evaluate.py
```

---

## Prédiction

```bash
python src/predict.py
```

---

## Résultats

Accuracy : 93.23 %

Precision : 93.26 %

Recall : 93.23 %

F1-score : 93.20 %

---

## Dataset

Le dataset contient cinq classes :

- bacterial_blight
- blast
- brown_spot
- healthy
- tungro

Découpage :

70 % Train

15 % Validation

15 % Test

---

## Licence

MIT License