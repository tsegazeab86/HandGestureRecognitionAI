"""Inspect the Hand Gesture AI dataset without changing it."""

from pathlib import Path
from collections import Counter

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "gesture_dataset.npz"


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}\n"
            "Run collect_data.py first."
        )

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        if "X" not in data or "y" not in data:
            raise ValueError(
                "Dataset must contain arrays named X and y."
            )

        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"]).astype(str)

    print("\n=== HAND GESTURE AI DATASET REPORT ===")
    print(f"Dataset file: {DATASET_PATH.name}")
    print(f"Feature shape: {X.shape}")
    print(f"Label shape:   {y.shape}")

    if X.ndim != 2 or X.shape[1] != 63:
        print("\nWARNING: Expected 63 features per sample.")

    if y.ndim != 1 or len(X) != len(y):
        raise ValueError(
            "The number of samples and labels does not match."
        )

    if len(y) == 0:
        print("\nWARNING: Dataset contains no samples.")
        return

    if not np.isfinite(X).all():
        print("\nWARNING: Dataset contains NaN or infinite values.")

    print(f"\nTotal samples: {len(y)}")
    print("\nSamples per label:")

    counts = Counter(y.tolist())

    for label, count in sorted(counts.items()):
        percentage = count / len(y) * 100
        print(f"{label:20} {count:5} samples ({percentage:.1f}%)")

    print("\nUnique labels found:")
    for label in sorted(counts):
        print(repr(label))

    print("\nDataset inspection finished.")
    print("No dataset files were modified.")


if __name__ == "__main__":
    main()