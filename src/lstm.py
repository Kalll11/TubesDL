import tensorflow as tf
from tensorflow.keras import layers, models

from src.embedding import EMBEDDING_DIM


def build_lstm(input_size, num_classes, learning_rate=0.001):
    model = models.Sequential([
        layers.Input(
            shape=(input_size, EMBEDDING_DIM)
        ),

        layers.Bidirectional(
            layers.LSTM(64, return_sequences=True)
        ),

        layers.Dropout(0.5),

        layers.Bidirectional(
            layers.LSTM(32, return_sequences=False)
        ),

        layers.Dropout(0.5),

        layers.Dense(20, activation="relu"),

        layers.Dense(
            num_classes,
            kernel_initializer="normal",
            activation="softmax",
        ),
    ], name="BiLSTM_EDA")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def get_callbacks():
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
        )
    ]
