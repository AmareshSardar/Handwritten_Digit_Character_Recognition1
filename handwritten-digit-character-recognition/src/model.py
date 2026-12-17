"""Convolutional Neural Network (CNN) model definition for digit and character recognition."""

from typing import List
import tensorflow as tf
from tensorflow.keras import layers, models


# Standard 10-class MNIST digit labels
MNIST_LABELS: List[str] = [str(i) for i in range(10)]

# Standard 47-class EMNIST Balanced labels
EMNIST_BALANCED_LABELS: List[str] = list(
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
)


def build_cnn_model(
    input_shape: tuple = (28, 28, 1),
    num_classes: int = 10,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    Build and compile a deep CNN model for handwritten digit/character classification.
    """
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            # Block 1
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            # Block 2
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            # Block 3
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            # Classification Head
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
