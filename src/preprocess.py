"""
Prétraitement des images
Détection des maladies du riz

- Redimensionnement
- Normalisation
- Data Augmentation
- Création des générateurs TensorFlow
"""


import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator


from config import (
    TRAIN_DIR,
    VALIDATION_DIR,
    TEST_DIR,
    IMAGE_SIZE,
    BATCH_SIZE
)



# ==============================
# Data Augmentation + Normalisation
# ==============================

train_datagen = ImageDataGenerator(

    rescale=1./255,

    rotation_range=25,

    width_shift_range=0.2,

    height_shift_range=0.2,

    zoom_range=0.2,

    shear_range=0.2,

    horizontal_flip=True,

    fill_mode="nearest"
)



# Validation et test
# Pas d'augmentation
# seulement normalisation

validation_datagen = ImageDataGenerator(

    rescale=1./255
)



test_datagen = ImageDataGenerator(

    rescale=1./255
)



# ==============================
# Chargement des images
# ==============================


def load_dataset():


    print("\nChargement du dataset...\n")



    train_data = train_datagen.flow_from_directory(

        TRAIN_DIR,

        target_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        class_mode="categorical"

    )



    validation_data = validation_datagen.flow_from_directory(

        VALIDATION_DIR,

        target_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        class_mode="categorical"

    )



    test_data = test_datagen.flow_from_directory(

        TEST_DIR,

        target_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        class_mode="categorical",

        shuffle=False

    )


    print("\nDataset chargé avec succès !")


    return (
        train_data,
        validation_data,
        test_data
    )



# ==============================
# Test du fichier
# ==============================


if __name__ == "__main__":


    train, validation, test = load_dataset()


    print("\nClasses détectées :")

    print(train.class_indices)


    print("\nNombre images entraînement :")

    print(train.samples)


    print("\nNombre images validation :")

    print(validation.samples)


    print("\nNombre images test :")

    print(test.samples)