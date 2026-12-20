"""Train and evaluate a custom Random Forest hand-gesture classifier."""
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "gesture_dataset.npz"
MODEL_PATH = BASE_DIR / "gesture_classifier.joblib"


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "gesture_dataset.npz was not found. Run collect_data.py first."
        )

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=str)

    if X.ndim != 2 or X.shape[1] != 63 or len(X) != len(y):
        raise ValueError("Dataset format is invalid; expected X=(samples, 63) and y=(samples,).")

    counts = Counter(y.tolist())
    print("Samples per gesture:")
    for label in sorted(counts):
        print(f"  {label}: {counts[label]}")

    too_few = {label: count for label, count in counts.items() if count < 10}
    if too_few:
        labels = ", ".join(f"{k} ({v})" for k, v in sorted(too_few.items()))
        raise ValueError(
            "Collect at least 10 samples for every class before training. "
            f"Too few: {labels}. Aim for 50-100 varied samples per gesture."
        )

    if len(counts) < 2:
        raise ValueError("Collect at least two different gesture classes before training.")

    # Stratification preserves each gesture's share in train/test sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"\nHold-out test accuracy: {accuracy:.1%}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix (labels shown below):")
    print("Label order:", list(model.classes_))
    print(confusion_matrix(y_test, predictions, labels=model.classes_))

    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved trained classifier to: {MODEL_PATH.name}")
    print("Next: integrate this file into the GUI and test on new hand poses.")
    print("Note: a random split of webcam frames can overestimate real-world accuracy; test again in a new run.")


if __name__ == "__main__":
    main()
