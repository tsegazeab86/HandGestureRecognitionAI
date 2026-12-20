
import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def recognize_gesture(hand):
    index = hand[8].y < hand[6].y
    middle = hand[12].y < hand[10].y
    ring = hand[16].y < hand[14].y
    little = hand[20].y < hand[18].y

    fingers = [index, middle, ring, little]

    if all(fingers):
        return "OPEN PALM"
    elif not any(fingers):
        return "FIST"
    elif fingers == [True, True, False, False]:
        return "PEACE"
    elif fingers == [True, False, False, False]:
        return "ONE FINGER"
    else:
        return "OTHER GESTURE"


camera = None

try:
    with vision.HandLandmarker.create_from_options(options) as detector:
        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            raise RuntimeError("Could not open webcam.")

        start_time = time.monotonic()
        print("Hand Gesture AI started!")
        print("Show your hand to the camera. Press Q to quit.")

        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read camera frame.")
                break

            frame = cv2.flip(frame, 1)
            height, width, _ = frame.shape

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(
                (time.monotonic() - start_time) * 1000
            )

            result = detector.detect_for_video(image, timestamp)

            if result.hand_landmarks:
                for hand_number, hand in enumerate(result.hand_landmarks):
                    for start, end in connections:
                        x1 = int(hand[start].x * width)
                        y1 = int(hand[start].y * height)
                        x2 = int(hand[end].x * width)
                        y2 = int(hand[end].y * height)

                        cv2.line(
                            frame, (x1, y1), (x2, y2),
                            (0, 255, 0), 2
                        )

                    for point in hand:
                        x = int(point.x * width)
                        y = int(point.y * height)
                        cv2.circle(
                            frame, (x, y), 5, (0, 0, 255), -1
                        )

                    gesture = recognize_gesture(hand)

                    cv2.putText(
                        frame,
                        gesture,
                        (20, 45 + hand_number * 45),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )
            else:
                cv2.putText(
                    frame, "Show your hand",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            cv2.imshow("Hand Gesture Recognition AI", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

except Exception as error:
    print("Error:", error)

finally:
    if camera is not None:
        camera.release()

    cv2.destroyAllWindows()
