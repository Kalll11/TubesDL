import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.embedding import (
    DATASET_CONFIG,
    read_dataset,
    build_vocabulary,
    load_glove,
    encode_dataset,
)

from src.lstm import build_lstm, get_callbacks


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR = ROOT / "results" / "bilstm"

SEEDS = [10, 11, 12, 13, 14]

BATCH_SIZE = 1024
MAX_EPOCHS = 100000
VALIDATION_SPLIT = 0.1


def train_baseline(dataset, glove_path):
    config = DATASET_CONFIG[dataset]

    train_rows = read_dataset(
        DATASET_DIR / "train" / dataset / "train.txt"
    )

    test_rows = read_dataset(
        DATASET_DIR / "test" / dataset / "test.txt"
    )

    vocabulary = build_vocabulary(train_rows + test_rows)

    word_vectors = load_glove(
        vocabulary,
        glove_path,
    )

    x_train, y_train = encode_dataset(
        train_rows, word_vectors, dataset
    )

    x_test, y_test = encode_dataset(
        test_rows, word_vectors, dataset
    )

    output_dir = RESULTS_DIR / dataset / "baseline"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for seed in SEEDS:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)

        print(f"\nDataset: {dataset.upper()}")
        print(f"Seed: {seed}")

        indices = np.random.default_rng(seed).permutation(
            len(x_train)
        )

        model = build_lstm(
            input_size=config["input_size"],
            num_classes=config["num_classes"],
        )

        start = time.perf_counter()

        history = model.fit(
            x_train[indices],
            y_train[indices],
            epochs=MAX_EPOCHS,
            batch_size=BATCH_SIZE,
            validation_split=VALIDATION_SPLIT,
            callbacks=get_callbacks(),
            shuffle=True,
            verbose=1,
        )

        training_time = time.perf_counter() - start

        loss, accuracy = model.evaluate(
            x_test, y_test, verbose=0
        )

        history_df = pd.DataFrame(history.history)

        history_df.insert(
            0, "epoch", range(1, len(history_df) + 1)
        )

        history_df.to_csv(
            output_dir / f"history_seed_{seed}.csv",
            index=False,
        )

        results.append({
            "dataset": dataset,
            "model": "BiLSTM",
            "experiment": "baseline",
            "seed": seed,
            "accuracy": accuracy,
            "loss": loss,
            "epochs": len(history_df),
            "training_time_seconds": training_time,
        })

        pd.DataFrame(results).to_csv(
            output_dir / "seed_results.csv",
            index=False,
        )

        print(f"Test accuracy: {accuracy * 100:.2f}%")

        del model

    results_df = pd.DataFrame(results)

    summary = {
        "dataset": dataset,
        "model": "BiLSTM",
        "experiment": "baseline",
        "num_seeds": len(SEEDS),
        "mean_accuracy": results_df["accuracy"].mean(),
        "std_accuracy": results_df["accuracy"].std(ddof=0),
    }

    pd.DataFrame([summary]).to_csv(
        output_dir / "summary.csv",
        index=False,
    )

    print(
        f"\nMean accuracy: "
        f"{summary['mean_accuracy'] * 100:.2f}%"
    )

    return summary
