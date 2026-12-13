import gc
import json
import time

import numpy as np
import pandas as pd
import tensorflow as tf

from src.embedding import (
    DATASET_CONFIG,
    EMBEDDING_DIM,
    read_dataset,
    build_vocabulary,
    load_glove,
    encode_dataset,
)
from src.lstm import build_lstm, get_callbacks
from src.train_lstm import (
    ROOT,
    DATASET_DIR,
    RESULTS_DIR,
    SEEDS,
    TRAINING_SIZES,
    BATCH_SIZE,
    MAX_EPOCHS,
    get_subset_indices,
)


EDA_DIR = ROOT / "results" / "eda"


def make_batches(rows, word_vectors, dataset, seed, shuffle=False):
    config = DATASET_CONFIG[dataset]

    word_ids = {
        word: i
        for i, word in enumerate(word_vectors, start=1)
    }

    matrix = np.zeros(
        (len(word_ids) + 1, EMBEDDING_DIM),
        dtype=np.float32,
    )

    for word, i in word_ids.items():
        matrix[i] = word_vectors[word]

    tokens = np.zeros(
        (len(rows), config["input_size"]),
        dtype=np.int32,
    )

    labels = np.zeros(
        (len(rows), config["num_classes"]),
        dtype=np.float32,
    )

    for i, (label, text) in enumerate(rows):
        words = text.split()[:config["input_size"]]

        tokens[i, :len(words)] = [
            word_ids.get(word, 0)
            for word in words
        ]

        labels[i, label] = 1.0

    vectors = tf.constant(matrix)

    batches = tf.data.Dataset.from_tensor_slices(
        (tokens, labels)
    )

    if shuffle:
        batches = batches.shuffle(
            len(rows),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    return (
        batches
        .batch(BATCH_SIZE)
        .map(
            lambda x, y: (tf.gather(vectors, x), y),
            num_parallel_calls=1,
        )
        .prefetch(1)
    )


def train_eda(dataset, glove_path, train_size=None, seeds=None, learning_rate=0.001):
    if train_size not in TRAINING_SIZES:
        raise ValueError("Invalid training size")

    seeds = SEEDS if seeds is None else seeds
    config = DATASET_CONFIG[dataset]
    size_name = "full" if train_size is None else str(train_size)

    original_rows = read_dataset(
        DATASET_DIR / "train" / dataset / "train.txt"
    )

    test_rows = read_dataset(
        DATASET_DIR / "test" / dataset / "test.txt"
    )

    eda_dir = EDA_DIR / dataset / size_name

    experiment_name = (
        "eda" if learning_rate == 0.001
        else f"eda_lr_{learning_rate}"
    )

    output_dir = (
        RESULTS_DIR / dataset / experiment_name / size_name
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    vocabulary = build_vocabulary(
        original_rows + test_rows
    )

    for seed in SEEDS:
        path = eda_dir / f"seed_{seed}" / "augmented_train.txt"

        vocabulary.update(
            build_vocabulary(read_dataset(path))
        )

    word_vectors = load_glove(vocabulary, glove_path)

    x_test, y_test = encode_dataset(
        test_rows, word_vectors, dataset
    )

    results_path = output_dir / "seed_results.csv"

    results = (
        pd.read_csv(results_path).to_dict("records")
        if results_path.exists()
        else []
    )

    completed = {int(row["seed"]) for row in results}

    for seed in seeds:
        if seed in completed:
            print(f"Seed {seed} already completed")
            continue

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)

        seed_dir = eda_dir / f"seed_{seed}"

        with (seed_dir / "manifest.json").open(
            encoding="utf-8"
        ) as file:
            manifest = json.load(file)

        train_rows = read_dataset(
            seed_dir / "augmented_train.txt"
        )

        val_rows = read_dataset(
            seed_dir / "validation_original.txt"
        )

        indices = get_subset_indices(
            len(original_rows),
            train_size,
            seed,
        )

        split_at = int(len(indices) * 0.9)

        expected_val = [
            original_rows[i]
            for i in indices[split_at:]
        ]

        assert val_rows == expected_val
        assert len(train_rows) == manifest[
            "augmented_training_rows_written"
        ]
        assert len(val_rows) == manifest[
            "validation_rows_original"
        ]

        print(f"\nDataset: {dataset.upper()}")
        print(f"Training size: {size_name}")
        print(f"Seed: {seed}")
        print(f"Augmented samples: {len(train_rows)}")
        print(f"Validation samples: {len(val_rows)}")

        train_batches = make_batches(
            train_rows,
            word_vectors,
            dataset,
            seed,
            shuffle=True,
        )

        val_batches = make_batches(
            val_rows,
            word_vectors,
            dataset,
            seed,
        )

        model = build_lstm(
            input_size=config["input_size"],
            num_classes=config["num_classes"],
            learning_rate=learning_rate,
        )

        start = time.perf_counter()

        history = model.fit(
            train_batches,
            validation_data=val_batches,
            epochs=MAX_EPOCHS,
            callbacks=get_callbacks(),
            shuffle=False,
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
            "experiment": experiment_name,
            "learning_rate": learning_rate,
            "training_size": size_name,
            "actual_samples": len(indices),
            "augmented_samples": len(train_rows),
            "validation_samples": len(val_rows),
            "alpha": manifest["alpha"],
            "n_aug": manifest["n_aug_per_source_requested"],
            "seed": seed,
            "accuracy": accuracy,
            "loss": loss,
            "epochs": len(history_df),
            "training_time_seconds": training_time,
        })

        pd.DataFrame(results).to_csv(
            results_path,
            index=False,
        )

        print(f"Test accuracy: {accuracy * 100:.2f}%")

        del model, history
        del train_batches, val_batches
        del train_rows, val_rows

        gc.collect()

    results_df = pd.DataFrame(results)

    summary = {
        "dataset": dataset,
        "model": "BiLSTM",
        "experiment": experiment_name,
        "learning_rate": learning_rate,
        "training_size": size_name,
        "actual_samples": manifest["actual_selected_samples"]
        if seeds and any(s not in completed for s in seeds)
        else int(results_df["actual_samples"].iloc[0]),
        "num_seeds": len(results_df),
        "mean_accuracy": results_df["accuracy"].mean(),
        "std_accuracy": results_df["accuracy"].std(ddof=0),
    }

    pd.DataFrame([summary]).to_csv(
        output_dir / "summary.csv",
        index=False,
    )

    return summary
