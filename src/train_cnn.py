import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.cnn import build_cnn, get_callbacks
from src.embedding import (
    DATASET_CONFIG,
    GLOVE_PATH,
    build_vocabulary,
    encode_dataset,
    load_glove,
    read_dataset,
)


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR = ROOT / "results" / "cnn"

SEEDS = [10, 11, 12, 13, 14]
TRAINING_SIZES = [500, 2000, 5000, None]

BATCH_SIZE = 1024
MAX_EPOCHS = 100000
VALIDATION_SPLIT = 0.1


def get_subset_indices(total_rows, train_size, seed):
    """Return reproducible subset indices matching the BiLSTM baseline splits."""
    indices = np.random.default_rng(seed).permutation(
        total_rows
    )

    if train_size is not None:
        indices = indices[:train_size]

    return indices


def train_baseline(dataset, glove_path=GLOVE_PATH, train_size=None):
    """Train the CNN baseline across 5 seeds for a given dataset and training size."""
    if train_size not in TRAINING_SIZES:
        raise ValueError("Invalid training size")

    config = DATASET_CONFIG[dataset]

    train_rows = read_dataset(
        DATASET_DIR / "train" / dataset / "train.txt"
    )

    test_rows = read_dataset(
        DATASET_DIR / "test" / dataset / "test.txt"
    )

    size_name = (
        "full" if train_size is None else str(train_size)
    )

    actual_size = (
        len(train_rows)
        if train_size is None
        else min(train_size, len(train_rows))
    )

    vocabulary = build_vocabulary(train_rows + test_rows)

    word_vectors = load_glove(
        vocabulary,
        glove_path,
    )

    x_test, y_test = encode_dataset(
        test_rows, word_vectors, dataset
    )

    output_dir = RESULTS_DIR / dataset / "baseline"

    if train_size is not None:
        output_dir = output_dir / size_name

    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for seed in SEEDS:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)

        indices = get_subset_indices(
            len(train_rows),
            train_size,
            seed,
        )

        selected_rows = [
            train_rows[i] for i in indices
        ]

        x_train, y_train = encode_dataset(
            selected_rows,
            word_vectors,
            dataset,
        )

        pd.DataFrame({
            "row_index": indices
        }).to_csv(
            output_dir / f"subset_seed_{seed}.csv",
            index=False,
        )

        print(f"\nDataset: {dataset.upper()}")
        print(f"Training size: {size_name}")
        print(f"Actual samples: {actual_size}")
        print(f"Seed: {seed}")

        model = build_cnn(
            input_size=config["input_size"],
            num_classes=config["num_classes"],
        )

        start = time.perf_counter()

        history = model.fit(
            x_train,
            y_train,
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
            "model": "CNN",
            "experiment": "baseline",
            "training_size": size_name,
            "actual_samples": actual_size,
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

        del model, x_train, y_train

    results_df = pd.DataFrame(results)

    summary = {
        "dataset": dataset,
        "model": "CNN",
        "experiment": "baseline",
        "training_size": size_name,
        "actual_samples": actual_size,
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
