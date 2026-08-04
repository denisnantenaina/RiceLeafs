"""
Programme de séparation du dataset
Détection des maladies du riz

Division :
- 70% Train
- 15% Validation
- 15% Test
"""
print("Fichier split_dataset.py lancé")

import os
import shutil
import random

from config import (
    RAW_DATA_DIR,
    TRAIN_DIR,
    VALIDATION_DIR,
    TEST_DIR,
    CLASSES
)



# Pour obtenir toujours le même résultat
random.seed(42)



# Pourcentage de séparation

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15



def create_folder(path):
    """
    Création d'un dossier s'il n'existe pas
    """

    if not os.path.exists(path):
        os.makedirs(path)



def split_images():

    print("\n===== Début séparation dataset =====\n")


    for classe in CLASSES:


        print("Traitement :", classe)


        # Dossier source

        source_folder = os.path.join(
            RAW_DATA_DIR,
            classe
        )


        # Dossiers destination

        train_folder = os.path.join(
            TRAIN_DIR,
            classe
        )


        validation_folder = os.path.join(
            VALIDATION_DIR,
            classe
        )


        test_folder = os.path.join(
            TEST_DIR,
            classe
        )


        # Création dossiers

        create_folder(train_folder)
        create_folder(validation_folder)
        create_folder(test_folder)



        # Récupération des images

        images = os.listdir(source_folder)


        # Mélange aléatoire

        random.shuffle(images)



        # Nombre total

        total = len(images)



        # Calcul séparation

        train_end = int(total * TRAIN_RATIO)

        validation_end = int(
            total * (TRAIN_RATIO + VALIDATION_RATIO)
        )



        train_images = images[:train_end]

        validation_images = images[
            train_end:validation_end
        ]

        test_images = images[
            validation_end:
        ]



        # Copie des images

        copy_images(
            train_images,
            source_folder,
            train_folder
        )


        copy_images(
            validation_images,
            source_folder,
            validation_folder
        )


        copy_images(
            test_images,
            source_folder,
            test_folder
        )



        print(
            "Train:",
            len(train_images),
            "| Validation:",
            len(validation_images),
            "| Test:",
            len(test_images)
        )



    print("\n===== Séparation terminée =====")





def copy_images(images, source, destination):

    """
    Copie les images vers le nouveau dossier
    """

    for image in images:


        source_file = os.path.join(
            source,
            image
        )


        destination_file = os.path.join(
            destination,
            image
        )


        shutil.copy2(
            source_file,
            destination_file
        )





if __name__ == "__main__":

    split_images()