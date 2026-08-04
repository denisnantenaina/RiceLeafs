from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

import numpy as np
import os

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

model = load_model("models/rice_model.keras")

classes = [
    "Bacterial Blight",
    "Blast",
    "Brown Spot",
    "Healthy",
    "Tungro"
]


def predict_image(img_path):

    img = image.load_img(img_path, target_size=(224,224))

    img = image.img_to_array(img)

    img = img/255.0

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    classe = classes[np.argmax(prediction)]

    confidence = np.max(prediction)*100

    return classe, confidence


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)

    file.save(filepath)

    disease, confidence = predict_image(filepath)

    return render_template(
        "result.html",
        disease=disease,
        confidence=round(confidence,2),
        image=file.filename
    )


@app.route("/about")
def about():
    return render_template("about.html")


if __name__=="__main__":
    app.run(debug=True)