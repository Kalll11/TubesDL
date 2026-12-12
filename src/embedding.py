from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

EMBEDDING_DIM = 300

GLOVE_PATH = ROOT / "embeddings" / "glove.840B.300d.txt"

DATASET_CONFIG = {
    "cr": {"input_size": 50, "num_classes": 2},
    "pc": {"input_size": 25, "num_classes": 2},
    "sst2": {"input_size": 50, "num_classes": 2},
    "subj": {"input_size": 40, "num_classes": 2},
    "trec": {"input_size": 25, "num_classes": 6},
}


def read_dataset(path):
    rows = []

    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            label, text = line.rstrip("\r\n").split("\t", 1)
            rows.append((int(label), text))

    return rows


def build_vocabulary(rows):
    return {
        word
        for _, text in rows
        for word in text.split()
    }


def load_glove(vocabulary, glove_path=GLOVE_PATH):
    word_vectors = {}

    with Path(glove_path).open("r", encoding="utf-8") as file:
        for line in file:
            parts = line.rstrip().split()

            if len(parts) != EMBEDDING_DIM + 1:
                continue

            word = parts[0]

            if word in vocabulary:
                word_vectors[word] = np.asarray(
                    parts[1:],
                    dtype=np.float32,
                )

    print(f"Vocabulary: {len(vocabulary)}")
    print(f"GloVe matches: {len(word_vectors)}")

    if vocabulary:
        coverage = len(word_vectors) / len(vocabulary) * 100
        print(f"GloVe coverage: {coverage:.2f}%")

    return word_vectors


def encode_dataset(rows, word_vectors, dataset):
    config = DATASET_CONFIG[dataset]

    input_size = config["input_size"]
    num_classes = config["num_classes"]

    x = np.zeros(
        (len(rows), input_size, EMBEDDING_DIM),
        dtype=np.float32,
    )

    y = np.zeros(
        (len(rows), num_classes),
        dtype=np.float32,
    )

    for i, (label, text) in enumerate(rows):
        words = text.split()[:input_size]

        for j, word in enumerate(words):
            if word in word_vectors:
                x[i, j] = word_vectors[word]

        y[i, label] = 1.0

    return x, y
