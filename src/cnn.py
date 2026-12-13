import tensorflow as tf
from tensorflow.keras import layers, models

from src.embedding import EMBEDDING_DIM


def build_cnn(input_size, num_classes):
    """Build the 1D-CNN text classifier described in the EDA paper (Section 9.1)."""
    model = models.Sequential([
        layers.Input(
            shape=(input_size, EMBEDDING_DIM)
        ),

        layers.Conv1D(
            filters=128,
            kernel_size=5,
            activation="relu",
        ),

        layers.GlobalMaxPooling1D(),

        layers.Dense(20, activation="relu"),

        layers.Dense(
            num_classes,
            kernel_initializer="normal",
            activation="softmax",
        ),
    ], name="CNN_EDA")

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def get_callbacks():
    """Return training callbacks matching the EDA paper early stopping setup."""
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
        )
    ]
