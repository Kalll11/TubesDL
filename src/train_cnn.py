import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.cnn import build_cnn, build_multifilter_cnn, get_callbacks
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
EDA_DIR = ROOT / "results" / "eda"
RESULTS_DIR = ROOT / "results" / "cnn"

SEEDS = [10, 11, 12, 13, 14]
TRAINING_SIZES = [500, 2000, 5000, None]

BATCH_SIZE = 1024
MAX_EPOCHS = 100000
VALIDATION_SPLIT = 0.1


class EncodedBatchSequence(tf.keras.utils.Sequence):
    """Encode text batches on the fly to avoid high RAM usage on augmented sets."""

    def __init__(self, rows, word_vectors, dataset, batch_size=BATCH_SIZE, shuffle=True, seed=None):
        self.rows = list(rows)
        self.word_vectors = word_vectors
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(self.rows))
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.rows) / self.batch_size))

    def __getitem__(self, idx):
        batch_idx = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_rows = [self.rows[i] for i in batch_idx]
        return encode_dataset(batch_rows, self.word_vectors, self.dataset)

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.indices)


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


def _train_on_eda_splits(
    dataset,
    glove_path=GLOVE_PATH,
    train_size=None,
    experiment_name="eda",
    model_builder=build_cnn,
):
    """Train a CNN model using pre-generated EDA splits in results/eda/ across 5 seeds."""
    if train_size not in TRAINING_SIZES:
        raise ValueError("Invalid training size")

    config = DATASET_CONFIG[dataset]
    size_name = "full" if train_size is None else str(train_size)

    test_rows = read_dataset(
        DATASET_DIR / "test" / dataset / "test.txt"
    )

    seed_data = {}
    all_vocab_rows = list(test_rows)

    for seed in SEEDS:
        eda_seed_dir = EDA_DIR / dataset / size_name / f"seed_{seed}"
        aug_tr_rows = read_dataset(eda_seed_dir / "augmented_train.txt")
        val_rows = read_dataset(eda_seed_dir / "validation_original.txt")
        manifest = json.loads((eda_seed_dir / "manifest.json").read_text(encoding="utf-8"))

        seed_data[seed] = (aug_tr_rows, val_rows, manifest)
        all_vocab_rows.extend(aug_tr_rows)
        all_vocab_rows.extend(val_rows)

    vocabulary = build_vocabulary(all_vocab_rows)
    del all_vocab_rows

    word_vectors = load_glove(vocabulary, glove_path)
    x_test, y_test = encode_dataset(test_rows, word_vectors, dataset)

    output_dir = RESULTS_DIR / dataset / experiment_name
    if train_size is not None:
        output_dir = output_dir / size_name
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    alpha = None
    num_aug = None
    actual_size = None

    for seed in SEEDS:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)

        aug_tr_rows, val_rows, manifest = seed_data[seed]
        alpha = manifest["alpha"]
        num_aug = manifest["n_aug_per_source_requested"]
        actual_size = manifest["actual_selected_samples"]

        x_val, y_val = encode_dataset(val_rows, word_vectors, dataset)
        train_seq = EncodedBatchSequence(
            aug_tr_rows,
            word_vectors,
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            seed=seed,
        )

        print(f"\nDataset: {dataset.upper()} ({experiment_name})")
        print(f"Training size: {size_name} (alpha={alpha}, num_aug={num_aug})")
        print(f"Original samples: {actual_size} | Augmented train: {len(aug_tr_rows)} | Val: {len(val_rows)}")
        print(f"Seed: {seed}")

        model = model_builder(
            input_size=config["input_size"],
            num_classes=config["num_classes"],
        )

        start = time.perf_counter()

        history = model.fit(
            train_seq,
            epochs=MAX_EPOCHS,
            validation_data=(x_val, y_val),
            callbacks=get_callbacks(),
            verbose=1,
        )

        training_time = time.perf_counter() - start
        loss, accuracy = model.evaluate(x_test, y_test, verbose=0)

        history_df = pd.DataFrame(history.history)
        history_df.insert(0, "epoch", range(1, len(history_df) + 1))
        history_df.to_csv(
            output_dir / f"history_seed_{seed}.csv",
            index=False,
        )

        results.append({
            "dataset": dataset,
            "model": "CNN",
            "experiment": experiment_name,
            "training_size": size_name,
            "actual_samples": actual_size,
            "augmented_train_samples": len(aug_tr_rows),
            "alpha": alpha,
            "num_aug": num_aug,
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

        del model, train_seq, x_val, y_val

    results_df = pd.DataFrame(results)
    summary = {
        "dataset": dataset,
        "model": "CNN",
        "experiment": experiment_name,
        "training_size": size_name,
        "actual_samples": actual_size,
        "alpha": alpha,
        "num_aug": num_aug,
        "num_seeds": len(SEEDS),
        "mean_accuracy": results_df["accuracy"].mean(),
        "std_accuracy": results_df["accuracy"].std(ddof=0),
    }

    pd.DataFrame([summary]).to_csv(
        output_dir / "summary.csv",
        index=False,
    )

    print(f"\nMean accuracy ({experiment_name}): {summary['mean_accuracy'] * 100:.2f}%")

    return summary


def train_eda(dataset, glove_path=GLOVE_PATH, train_size=None):
    """Train standard single-filter CNN with EDA augmentation across 5 seeds."""
    return _train_on_eda_splits(
        dataset=dataset,
        glove_path=glove_path,
        train_size=train_size,
        experiment_name="eda",
        model_builder=build_cnn,
    )


def train_additional_multifilter_eda(dataset, glove_path=GLOVE_PATH, train_size=500):
    """Run additional experiment: multi-filter CNN (k=3,4,5 + dropout 0.5) on EDA splits."""
    return _train_on_eda_splits(
        dataset=dataset,
        glove_path=glove_path,
        train_size=train_size,
        experiment_name="additional_multifilter",
        model_builder=build_multifilter_cnn,
    )
