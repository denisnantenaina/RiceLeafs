"""
==================================================
Prédiction d'une image
Détection des maladies du riz
==================================================
"""

import numpy as np
import matplotlib.pyplot as plt

from tkinter import Tk
from tkinter.filedialog import askopenfilename

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

from config import IMAGE_SIZE


# ==========================================
# Chargement du modèle
# ==========================================

print("\nChargement du modèle...")

MODEL_PATH = "../models/rice_model.keras"

model = load_model(MODEL_PATH)

print("Modèle chargé avec succès !")


# ==========================================
# Classes
# ==========================================

CLASSES = [
    "bacterial_blight",
    "blast",
    "brown_spot",
    "healthy",
    "tungro"
]


# ==========================================
# Sélection de l'image
# ==========================================

Tk().withdraw()

image_path = askopenfilename(
    title="Choisir une image",
    filetypes=[
        ("Images", "*.jpg *.jpeg *.png")
    ]
)

if image_path == "":
    print("Aucune image sélectionnée.")
    exit()


print("\nImage sélectionnée :")
print(image_path)


# ==========================================
# Prétraitement
# ==========================================

img = image.load_img(
    image_path,
    target_size=IMAGE_SIZE
)

img_array = image.img_to_array(img)

img_array = img_array / 255.0

img_array = np.expand_dims(img_array, axis=0)


# ==========================================
# Prédiction
# ==========================================

prediction = model.predict(img_array)

predicted_index = np.argmax(prediction)

confidence = prediction[0][predicted_index] * 100

predicted_class = CLASSES[predicted_index]


# ==========================================
# Affichage console
# ==========================================

print("\n===============================")
print("Résultat")
print("===============================")

print("Maladie :", predicted_class)
print("Confiance : {:.2f}%".format(confidence))


# ==========================================
# Affichage image
# ==========================================

plt.figure(figsize=(7,7))

plt.imshow(img)

plt.axis("off")

plt.title(
    f"{predicted_class}\nConfiance : {confidence:.2f}%"
)

plt.show()