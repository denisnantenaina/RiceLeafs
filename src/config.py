# Configuration du projet Détection des maladies du riz

import os


# Chemin principal du projet
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Dossiers
RAW_DATA_DIR = os.path.join(BASE_DIR, "raw")

DATASET_DIR = os.path.join(BASE_DIR, "dataset")

TRAIN_DIR = os.path.join(DATASET_DIR, "train")

VALIDATION_DIR = os.path.join(DATASET_DIR, "validation")

TEST_DIR = os.path.join(DATASET_DIR, "test")


# Modèle
MODEL_DIR = os.path.join(BASE_DIR, "models")


# Résultats
RESULT_DIR = os.path.join(BASE_DIR, "results")


# Classes des maladies

CLASSES = [
    "bacterial_blight",
    "blast",
    "brown_spot",
    "healthy",
    "tungro"
]


# Paramètres images

IMAGE_SIZE = (224,224)

BATCH_SIZE = 32


# Entraînement

EPOCHS = 20

LEARNING_RATE = 0.001