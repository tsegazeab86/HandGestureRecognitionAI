"""Collect hand-landmark features for the Hand Gesture AI project.

Controls in the camera window:
  1-7 : choose the gesture label
  SPACE: save one sample for the selected gesture (a hand must be visible)
  S    : save pending samples into gesture_dataset.npz
  Q/ESC: save pending samples and quit

Collect a varied dataset: move the hand slightly, rotate it, and vary distance
and position between SPACE presses. Avoid capturing every sample from one
unchanged pose. This script appends to a compatible existing dataset.
"""
from collections import Counter
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from gesture_features import extract_features

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"
DATASET_PATH = BASE_DIR / "gesture_dataset.npz"

# Keep these labels identical to the names expected by the GUI/model.
GESTURES = {
    1: "ONE FINGER",
    2: "PEACE",
    3: "OPEN PALM",
    4: "FIST",
    5: "THUMBS UP",
    6: "THREE FINGERS",
    7: "FOUR FINGERS",
}

# MediaPipe hand landmark connections for drawing the detected hand.
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def load_existing_dataset():
    """Load and validate the current dataset without changing it."""
    if not DATASET_PATH.exists():
        return (
            np.empty((0, 63), dtype=np.float32),
            np.empty((0,), dtype="<U1"),
        )

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        if "X" not in data or "y" not in data:
            raise ValueError(
                "gesture_dataset.npz must contain arrays named 'X' and 'y'."
            )
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=str)

    if X.ndim != 2 or X.shape[1] != 63 or y.ndim != 1 or len(X) != len(y):
        raise ValueError(
            "Dataset format is invalid. Expected X=(samples, 63) and y=(samples,)."
        )

    allowed_labels = set(GESTURES.values())
    found_labels = set(y.tolist())
    unknown_labels = found_labels - allowed_labels
    if unknown_labels:
        raise ValueError(
            "The existing dataset contains labels this collector does not use: "
            f"{', '.join(sorted(unknown_labels))}. No data was changed. "
            "Check the label names before adding more samples."
        )

    return X, y


def draw_hand(frame, hand):
    """Draw landmark links and points on the preview frame."""
    height, width = frame.shape[:2]
    for start, end in CONNECTIONS:
        x1 = int(hand[start].x * width)
        y1 = int(hand[start].y * height)
        x2 = int(hand[end].x * width)
        y2 = int(hand[end].y * height)
        cv2.line(frame, (x1, y1), (x2, y2), (70, 220, 130), 2)

    for point in hand:
        x = int(point.x * width)
        y = int(point.y * height)
        cv2.circle(frame, (x, y), 4, (70, 100, 255), -1)


def put_text(frame, text, y, color=(245, 250, 255), scale=0.58):
    """Draw legible text with a dark backing panel."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = 12
    top = max(0, y - text_h - 8)
    right = min(frame.shape[1] - 1, x + text_w + 16)
    bottom = min(frame.shape[0] - 1, y + baseline + 6)
    cv2.rectangle(frame, (x, top), (right, bottom), (12, 20, 34), -1)
    cv2.putText(
        frame, text, (x + 8, y), font, scale, color, thickness, cv2.LINE_AA
    )


def save_dataset(base_X, base_y, pending_X, pending_y):
    """Append pending samples safely, then replace the in-memory base arrays."""
    if not pending_X:
        print("No new samples to save.")
        return base_X, base_y, pending_X, pending_y

    new_X = np.asarray(pending_X, dtype=np.float32)
    new_y = np.asarray(pending_y, dtype=str)
    combined_X = np.concatenate((base_X, new_X), axis=0)
    combined_y = np.concatenate((base_y, new_y), axis=0)

    # Write to a temporary file first so an interrupted write is less likely
    # to damage the previous dataset.
    temporary_path = DATASET_PATH.with_name("gesture_dataset.tmp.npz")
    try:
        np.savez_compressed(temporary_path, X=combined_X, y=combined_y)
        temporary_path.replace(DATASET_PATH)
    except Exception:
        if temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                pass
        raise

    print(f"Saved {len(new_y)} new samples to {DATASET_PATH.name}.")
    print(f"Total samples: {len(combined_y)}")
    print("Samples per gesture:")
    for label in sorted(set(combined_y.tolist())):
        print(f"  {label}: {int(np.count_nonzero(combined_y == label))}")

    # Clear pending entries after a successful save so S can be used repeatedly
    # without accidentally adding the same samples twice.
    return combined_X, combined_y, [], []


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"MediaPipe model not found: {MODEL_PATH}\n"
            "Place hand_landmarker.task beside collect_data.py."
        )

    base_X, base_y = load_existing_dataset()
    pending_X = []
    pending_y = []
    selected_key = 1
    current_features = None
    current_hand_label = "Right"
    last_capture_time = 0.0

    print("\nHAND GESTURE AI — DATA COLLECTION")
    print("Choose a label with keys 1-7:")
    for key, label in GESTURES.items():
        print(f"  {key}: {label}")
    print("SPACE = capture one sample | S = save | Q/ESC = save and quit")
    print("Vary hand angle, position, and distance between samples.\n")

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )

    detector = None
    camera = None
    try:
        detector = vision.HandLandmarker.create_from_options(options)
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            raise RuntimeError(
                "Could not open webcam. Close other camera apps and check "
                "Windows camera permissions."
            )

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        started_at = time.monotonic()
        window_name = "Hand Gesture AI - Data Collection"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a webcam frame.")
                break

            # Mirror the display, matching the project's GUI preprocessing.
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int((time.monotonic() - started_at) * 1000)
            result = detector.detect_for_video(mp_image, timestamp_ms)

            current_features = None
            current_hand_label = "Right"
            detected_hand = False
            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                draw_hand(frame, hand)
                detected_hand = True

                if result.handedness and result.handedness[0]:
                    current_hand_label = result.handedness[0][0].category_name

                current_features = extract_features(hand, current_hand_label)

            label = GESTURES[selected_key]
            existing_count = int(np.count_nonzero(base_y == label))
            pending_count = sum(1 for item in pending_y if item == label)

            put_text(frame, f"Selected: {selected_key} - {label}", 32, (100, 220, 255))
            put_text(
                frame,
                f"Samples for this label: {existing_count + pending_count}",
                64,
                (120, 255, 170),
            )
            put_text(
                frame,
                "HAND DETECTED" if detected_hand else "SHOW ONE HAND TO CAMERA",
                96,
                (120, 255, 170) if detected_hand else (120, 170, 255),
            )
            put_text(frame, "1-7: label | SPACE: capture | S: save | Q/ESC: save+quit", 128)
            put_text(
                frame,
                f"Unsaved samples this session: {len(pending_y)}",
                160,
                (255, 220, 130),
            )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            now = time.monotonic()

            if ord("1") <= key <= ord("7"):
                selected_key = key - ord("0")
                print(f"Selected gesture: {GESTURES[selected_key]}")
            elif key == ord(" "):
                # Cooldown prevents keyboard auto-repeat from recording the same
                # held key many times in a short burst.
                if now - last_capture_time < 0.22:
                    continue
                if current_features is None:
                    print("No hand detected. Show your hand, then press SPACE.")
                    continue
                pending_X.append(current_features.copy())
                pending_y.append(GESTURES[selected_key])
                last_capture_time = now
                print(
                    f"Captured {GESTURES[selected_key]} sample. "
                    f"Unsaved this session: {len(pending_y)}"
                )
            elif key in (ord("s"), ord("S")):
                base_X, base_y, pending_X, pending_y = save_dataset(
                    base_X, base_y, pending_X, pending_y
                )
            elif key in (ord("q"), ord("Q"), 27):
                base_X, base_y, pending_X, pending_y = save_dataset(
                    base_X, base_y, pending_X, pending_y
                )
                break

    finally:
        if camera is not None:
            camera.release()
        if detector is not None:
            detector.close()
        cv2.destroyAllWindows()

    print("Data collection finished.")
    print(f"Dataset file: {DATASET_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}")
        raise
