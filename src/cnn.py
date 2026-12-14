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


def build_multifilter_cnn(
    input_size,
    num_classes,
    kernel_sizes=(3, 4, 5),
    filters=128,
    dropout_rate=0.5,
):
    """Build a multi-filter 1D-CNN (Kim, 2014) with dropout for additional experiments."""
    inputs = layers.Input(shape=(input_size, EMBEDDING_DIM))
    pooled_branches = []

    for k in kernel_sizes:
        conv = layers.Conv1D(
            filters=filters,
            kernel_size=k,
            activation="relu",
        )(inputs)
        pooled_branches.append(layers.GlobalMaxPooling1D()(conv))

    merged = (
        layers.Concatenate()(pooled_branches)
        if len(pooled_branches) > 1
        else pooled_branches[0]
    )
    dropped = layers.Dropout(dropout_rate)(merged)
    hidden = layers.Dense(20, activation="relu")(dropped)
    outputs = layers.Dense(
        num_classes,
        kernel_initializer="normal",
        activation="softmax",
    )(hidden)

    model = models.Model(inputs=inputs, outputs=outputs, name="CNN_MultiFilter_EDA")
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
