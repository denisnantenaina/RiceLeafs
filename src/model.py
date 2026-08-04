"""
Modèle Deep Learning
Détection des maladies du riz

Architecture :
MobileNetV2 Transfer Learning
"""


import tensorflow as tf

from tensorflow.keras.models import Model

from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D
)

from tensorflow.keras.applications import MobileNetV2

from tensorflow.keras.optimizers import Adam


from config import (
    IMAGE_SIZE,
    LEARNING_RATE,
    CLASSES
)



def create_model():


    # Modèle de base MobileNetV2

    base_model = MobileNetV2(

        weights="imagenet",

        include_top=False,

        input_shape=(
            IMAGE_SIZE[0],
            IMAGE_SIZE[1],
            3
        )

    )


    # Bloquer les poids existants

    base_model.trainable = False



    # Nouvelles couches

    x = base_model.output


    x = GlobalAveragePooling2D()(x)


    x = Dropout(0.3)(x)


    output = Dense(

        len(CLASSES),

        activation="softmax"

    )(x)



    model = Model(

        inputs=base_model.input,

        outputs=output

    )



    # Compilation

    model.compile(

        optimizer=Adam(

            learning_rate=LEARNING_RATE

        ),

        loss="categorical_crossentropy",

        metrics=[
            "accuracy"
        ]

    )


    return model





if __name__ == "__main__":


    model = create_model()


    model.summary()