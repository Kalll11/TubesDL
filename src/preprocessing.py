import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = DATASET_DIR / "processed"

DATASETS = {
    "cr": 2,
    "pc": 2,
    "sst2": 2,
    "subj": 2,
    "trec": 6,
}


def clean_text(text):
    text = text.lower()
    text = text.replace(" 's", " is")
    text = text.replace("-", " ")
    text = text.replace("\t", " ")
    text = text.replace("\n", " ")
    text = text.replace("'", "")

    text = re.sub(r"[^a-z ]", " ", text)
    text = re.sub(r" +", " ", text)

    return text.strip()


def preprocess_file(source, destination, num_classes):
    destination.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    skipped = 0

    with source.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.rstrip("\r\n").split("\t", 1)

            if len(parts) != 2:
                raise ValueError(
                    f"Invalid format: {source}, line {line_number}"
                )

            label, text = parts
            label = int(label)

            if not 0 <= label < num_classes:
                raise ValueError(
                    f"Invalid label: {source}, line {line_number}"
                )

            text = clean_text(text)

            if not text:
                skipped += 1
                continue

            rows.append(f"{label}\t{text}\n")

    with destination.open("w", encoding="utf-8") as file:
        file.writelines(rows)

    return len(rows), skipped


def main():
    print("EDA Dataset Preprocessing")
    print("-" * 60)

    for dataset, num_classes in DATASETS.items():
        for split in ("train", "test"):
            source = (
                DATASET_DIR / split / dataset / f"{split}.txt"
            )

            destination = (
                OUTPUT_DIR / split / dataset / f"{split}.txt"
            )

            total, skipped = preprocess_file(
                source, destination, num_classes
            )

            print(
                f"{dataset.upper():<6} | "
                f"{split:<5} | "
                f"Rows: {total:>6} | "
                f"Skipped: {skipped}"
            )

    print("-" * 60)
    print("Preprocessing completed.")


if __name__ == "__main__":
    main()
