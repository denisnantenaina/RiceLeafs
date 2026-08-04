"""
Entraînement du modèle
Détection des maladies du riz par vision artificielle

Fonctions :
- Chargement du dataset
- Création du modèle MobileNetV2
- Entraînement
- Sauvegarde du meilleur modèle
- Génération des courbes Accuracy et Loss
"""


import os

import matplotlib.pyplot as plt


from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)


# Chargement dataset

from preprocess import load_dataset


# Création modèle

from model import create_model



# ==============================
# Paramètres
# ==============================


EPOCHS = 20


MODEL_PATH = "../models/rice_model.keras"


RESULT_PATH = "../results"



# Création dossiers

os.makedirs(
    "../models",
    exist_ok=True
)


os.makedirs(
    RESULT_PATH,
    exist_ok=True
)



# ==============================
# Chargement dataset
# ==============================


print("\n===== Chargement dataset =====")


train_generator, validation_generator, test_generator = load_dataset()



# ==============================
# Création modèle
# ==============================


print("\n===== Création du modèle =====\n")


model = create_model()



model.summary()



# ==============================
# Callbacks
# ==============================


checkpoint = ModelCheckpoint(

    filepath=MODEL_PATH,

    monitor="val_accuracy",

    save_best_only=True,

    mode="max",

    verbose=1

)



early_stop = EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True,

    verbose=1

)



callbacks = [

    checkpoint,

    early_stop

]



# ==============================
# Entraînement
# ==============================


print("\n===== Début entraînement =====\n")



history = model.fit(

    train_generator,

    validation_data=validation_generator,

    epochs=EPOCHS,

    callbacks=callbacks

)



print("\n===== Entraînement terminé =====")



# ==============================
# Sauvegarde finale
# ==============================


model.save(

    "../models/final_rice_model.keras"

)


print("\nModèle sauvegardé !")



# ==============================
# Courbe Accuracy
# ==============================


plt.figure(figsize=(8,5))


plt.plot(

    history.history["accuracy"],

    label="Train"

)



plt.plot(

    history.history["val_accuracy"],

    label="Validation"

)



plt.title(
    "Evolution Accuracy"
)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Accuracy"
)


plt.legend()



plt.savefig(

    "../results/accuracy.png"

)



plt.close()



# ==============================
# Courbe Loss
# ==============================


plt.figure(figsize=(8,5))


plt.plot(

    history.history["loss"],

    label="Train"

)



plt.plot(

    history.history["val_loss"],

    label="Validation"

)



plt.title(

    "Evolution Loss"

)



plt.xlabel(

    "Epoch"

)



plt.ylabel(

    "Loss"

)



plt.legend()



plt.savefig(

    "../results/loss.png"

)



plt.close()



print("\nCourbes enregistrées dans results/")



print("\n===== FIN PROGRAMME =====")