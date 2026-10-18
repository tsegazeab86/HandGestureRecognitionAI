
import cv2
import mediapipe as mp
import time
import math

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"AI model not found: {MODEL_PATH}\n"
        "Make sure hand_landmarker.task is in the project folder."
    )


# ==========================================
# 2. MEDIAPIPE HAND LANDMARKER
# ==========================================

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)


# Lines connecting the 21 hand landmarks
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


# ==========================================
# 3. GESTURE RECOGNITION
# ==========================================

import math


def recognize_gesture(hand, hand_label):
    # Detect extended fingers
    index = hand[8].y < hand[6].y
    middle = hand[12].y < hand[10].y
    ring = hand[16].y < hand[14].y
    little = hand[20].y < hand[18].y

    fingers = [index, middle, ring, little]

    # Estimate thumb extension
    if hand_label == "Right":
        thumb = hand[4].x < hand[3].x
    else:
        thumb = hand[4].x > hand[3].x

    finger_count = sum(fingers) + int(thumb)

    # Detect thumbs up
    thumbs_up = (
        hand[4].y < hand[3].y
        and hand[3].y < hand[2].y
        and not any(fingers)
    )

    if thumbs_up:
        return "THUMBS UP", 1

    # Detect OK sign using thumb-index fingertip distance
    tip_distance = math.hypot(
        hand[4].x - hand[8].x,
        hand[4].y - hand[8].y
    )

    palm_size = math.hypot(
        hand[0].x - hand[9].x,
        hand[0].y - hand[9].y
    )

    ok_sign = (
        palm_size > 0
        and tip_distance < 0.25 * palm_size
        and middle and ring and little
    )

    if ok_sign:
        return "OK SIGN", 3

    # I LOVE YOU: thumb, index and little finger
    if (
        thumb and index and little
        and not middle and not ring
    ):
        return "I LOVE YOU", 3

    # CALL ME: thumb and little finger
    if (
        thumb and little
        and not index and not middle and not ring
    ):
        return "CALL ME", 2

    # ROCK: index and little finger
    if (
        index and little
        and not middle and not ring and not thumb
    ):
        return "ROCK", 2

    # Peace sign
    if (
        index and middle
        and not ring and not little and not thumb
    ):
        return "PEACE", 2

    # One finger
    if index and not middle and not ring and not little and not thumb:
        return "ONE FINGER", 1

    # Three fingers
    if (
        index and middle and ring
        and not little and not thumb
    ):
        return "THREE FINGERS", 3

    # Four fingers, thumb folded
    if all(fingers) and not thumb:
        return "FOUR FINGERS", 4

    # Open palm
    if all(fingers) and thumb:
        return "OPEN PALM", 5

    # Fist
    if not any(fingers) and not thumb:
        return "FIST", 0

    return f"{finger_count} FINGERS", finger_count



# ==========================================
# 4. DRAW HAND LANDMARKS
# ==========================================

def draw_hand(frame, hand):
    height, width, _ = frame.shape

    # Draw connections
    for start, end in CONNECTIONS:
        x1 = int(hand[start].x * width)
        y1 = int(hand[start].y * height)
        x2 = int(hand[end].x * width)
        y2 = int(hand[end].y * height)

        cv2.line(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

    # Draw landmark points
    for point in hand:
        x = int(point.x * width)
        y = int(point.y * height)

        cv2.circle(
            frame,
            (x, y),
            5,
            (0, 0, 255),
            -1,
        )


# ==========================================
# 5. MAIN WEBCAM APPLICATION
# ==========================================

def main():
    camera = None

    try:
        with vision.HandLandmarker.create_from_options(options) as detector:

            # Open the default webcam
            camera = cv2.VideoCapture(0)

            if not camera.isOpened():
                raise RuntimeError(
                    "Could not open webcam. "
                    "Check camera permissions or try camera index 1."
                )

            start_time = time.monotonic()

            print("================================")
            print(" Hand Gesture Recognition AI")
            print("================================")
            print("Webcam started successfully!")
            print("Show your hand to the camera.")
            print("Press Q to quit.")

            while True:
                success, frame = camera.read()

                if not success:
                    print("Could not read webcam frame.")
                    break

                # Mirror the webcam view
                frame = cv2.flip(frame, 1)

                # Convert BGR image to RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                # Create MediaPipe image
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                # VIDEO mode requires increasing timestamps
                timestamp_ms = int(
                    (time.monotonic() - start_time) * 1000
                )

                result = detector.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )

                if result.hand_landmarks:
                    for hand_number, hand in enumerate(
                        result.hand_landmarks
                    ):
                        # Draw the hand skeleton
                        draw_hand(frame, hand)

                        # Get predicted hand label
                        hand_label = "Right"

                        if hand_number < len(result.handedness):
                            categories = result.handedness[hand_number]

                            if categories:
                                hand_label = categories[0].category_name

                        # Recognize the gesture
                        gesture, finger_count = recognize_gesture(
                            hand,
                            hand_label,
                        )

                        # Display gesture and finger count
                        label = (
                            f"{gesture} | Fingers: {finger_count}"
                        )

                        cv2.putText(
                            frame,
                            label,
                            (20, 45 + hand_number * 45),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2,
                            cv2.LINE_AA,
                        )

                else:
                    cv2.putText(
                        frame,
                        "Show your hand",
                        (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )

                # Display project name
                cv2.putText(
                    frame,
                    "Hand Gesture AI",
                    (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                # Show webcam window
                cv2.imshow(
                    "Hand Gesture Recognition AI",
                    frame,
                )

                # Press Q to exit
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except Exception as error:
        print(f"\nError: {error}")

    finally:
        if camera is not None:
            camera.release()

        cv2.destroyAllWindows()
        print("Hand Gesture AI stopped.")


# ==========================================
# 6. START APPLICATION
# ==========================================

if __name__ == "__main__":
    main()
