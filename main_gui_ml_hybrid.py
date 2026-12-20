import cv2
import joblib
import numpy as np
import mediapipe as mp
import tkinter as tk
import time
import math
from tkinter import messagebox
from pathlib import Path
from collections import Counter
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageTk
from gesture_features import extract_features


# -------------------- Configuration --------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"
CLASSIFIER_PATH = BASE_DIR / "gesture_classifier.joblib"

BG = "#0B1120"
PANEL = "#121C30"
PANEL_LIGHT = "#17243B"
TEXT = "#E5EDF8"
MUTED = "#91A2BC"
BLUE = "#60A5FA"
GREEN = "#34D399"
RED = "#F87171"

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


# -------------------- Gesture classification --------------------
def landmark_distance(a, b):
    """3D distance between two normalized MediaPipe landmarks."""
    return math.sqrt(
        (a.x - b.x) ** 2 +
        (a.y - b.y) ** 2 +
        (a.z - b.z) ** 2
    )


def joint_angle(a, b, c):
    """Return the angle ABC in degrees using 3D landmark coordinates."""
    ba = (a.x - b.x, a.y - b.y, a.z - b.z)
    bc = (c.x - b.x, c.y - b.y, c.z - b.z)
    dot = sum(x * y for x, y in zip(ba, bc))
    norm_ba = math.sqrt(sum(x * x for x in ba))
    norm_bc = math.sqrt(sum(x * x for x in bc))
    if norm_ba == 0 or norm_bc == 0:
        return 0.0
    cosine = max(-1.0, min(1.0, dot / (norm_ba * norm_bc)))
    return math.degrees(math.acos(cosine))


def recognize_gesture(hand, hand_label):
    """Estimate common gestures from 3D hand landmarks.

    This classifier uses geometric rules rather than a custom-trained model.
    Using joint angles and 3D distances is generally less sensitive to hand
    tilt than checking landmark y-coordinates alone, but it is still an
    approximation and can misclassify unusual poses.
    """
    # Index, middle, ring and little finger landmark groups: MCP, PIP, DIP, TIP.
    finger_groups = [
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    ]

    fingers = []
    wrist = hand[0]
    for mcp_i, pip_i, dip_i, tip_i in finger_groups:
        mcp, pip, dip, tip = (
            hand[mcp_i], hand[pip_i], hand[dip_i], hand[tip_i]
        )
        pip_angle = joint_angle(mcp, pip, dip)
        dip_angle = joint_angle(pip, dip, tip)
        tip_reaches_out = landmark_distance(tip, wrist) > (
            landmark_distance(pip, wrist) * 1.06
        )
        fingers.append(
            pip_angle >= 150 and dip_angle >= 140 and tip_reaches_out
        )

    index, middle, ring, little = fingers

    # Thumb extension is estimated by comparing how far the thumb tip and
    # thumb joint are from the index-finger base.
    thumb_tip_to_index_base = landmark_distance(hand[4], hand[5])
    thumb_joint_to_index_base = landmark_distance(hand[3], hand[5])
    thumb = (
        thumb_tip_to_index_base > thumb_joint_to_index_base * 1.12
        and thumb_tip_to_index_base > landmark_distance(hand[0], hand[9]) * 0.45
    )

    # Thumbs-up: thumb points upward while all four fingers are curled.
    thumbs_up = (
        hand[4].y < hand[3].y < hand[2].y
        and not any(fingers)
    )
    if thumbs_up:
        return "THUMBS UP", 1

    # OK sign: thumb/index tips nearly touch while the other three fingers extend.
    tip_distance = landmark_distance(hand[4], hand[8])
    palm_size = landmark_distance(hand[0], hand[9])
    if (
        palm_size > 0
        and tip_distance < 0.28 * palm_size
        and middle and ring and little
    ):
        return "OK SIGN", 3

    finger_count = sum(fingers) + int(thumb)

    if thumb and index and little and not middle and not ring:
        return "I LOVE YOU", 3
    if thumb and little and not index and not middle and not ring:
        return "CALL ME", 2
    if index and little and not middle and not ring and not thumb:
        return "ROCK", 2
    if index and middle and not ring and not little and not thumb:
        return "PEACE", 2
    if index and not middle and not ring and not little and not thumb:
        return "ONE FINGER", 1
    if index and middle and ring and not little and not thumb:
        return "THREE FINGERS", 3
    if all(fingers) and not thumb:
        return "FOUR FINGERS", 4
    if all(fingers) and thumb:
        return "OPEN PALM", 5
    if not any(fingers) and not thumb:
        return "FIST", 0

    return f"{finger_count} FINGERS", finger_count


def draw_hand(frame, hand):
    """Draw landmark connections and dots onto an OpenCV frame."""
    height, width = frame.shape[:2]

    for start, end in CONNECTIONS:
        x1, y1 = int(hand[start].x * width), int(hand[start].y * height)
        x2, y2 = int(hand[end].x * width), int(hand[end].y * height)
        cv2.line(frame, (x1, y1), (x2, y2), (70, 220, 130), 2)

    for point in hand:
        x, y = int(point.x * width), int(point.y * height)
        cv2.circle(frame, (x, y), 5, (70, 100, 255), -1)


# -------------------- GUI application --------------------
class HandGestureApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Hand Gesture AI | Live Dashboard")
        self.root.geometry("1320x820")
        self.root.minsize(1080, 700)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.bind("<KeyPress-q>", lambda _event: self.on_close())
        self.root.bind("<KeyPress-Q>", lambda _event: self.on_close())

        self.started_at = time.monotonic()
        self.last_hand_time = self.started_at
        self.candidate_since = self.started_at
        self.candidate_gesture = None
        self.last_recorded_gesture = None
        self.active_gesture = "NO HAND DETECTED"
        self.active_count = 0
        self.gesture_counts = Counter()
        self.total_events = 0
        self.photo = None
        self.closed = False

        self._build_ui()

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"AI model not found: {MODEL_PATH}\n"
                "Put hand_landmarker.task beside this Python file."
            )

        if not CLASSIFIER_PATH.exists():
            raise FileNotFoundError(
                f"Trained classifier not found: {CLASSIFIER_PATH}\n"
                "Run collect_data.py and train_model.py before using this ML GUI."
            )
        self.classifier = joblib.load(CLASSIFIER_PATH)

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.camera = cv2.VideoCapture(0)

        if not self.camera.isOpened():
            self.detector.close()
            raise RuntimeError(
                "Could not open the webcam. Close other camera apps and check Windows camera permissions."
            )

        self.status_value.config(text="● CAMERA LIVE", fg=GREEN)
        self.root.after(10, self.update_frame)

    def _build_ui(self):
        # Header
        header = tk.Frame(self.root, bg=BG, padx=22, pady=16)
        header.pack(fill="x")

        title_area = tk.Frame(header, bg=BG)
        title_area.pack(side="left", fill="x", expand=True)
        tk.Label(
            title_area, text="HAND GESTURE AI", bg=BG, fg=TEXT,
            font=("Segoe UI", 22, "bold")
        ).pack(anchor="w")
        tk.Label(
            title_area,
            text="Custom-trained ML + landmark cross-check • Hand tracking • Live statistics",
            bg=BG, fg=MUTED, font=("Segoe UI", 10)
        ).pack(anchor="w", pady=(3, 0))

        self.status_value = tk.Label(
            header, text="● CAMERA STARTING", bg=BG, fg=BLUE,
            font=("Segoe UI", 10, "bold")
        )
        self.status_value.pack(side="right", padx=(12, 4))

        # Main content
        content = tk.Frame(self.root, bg=BG, padx=20, pady=0)
        content.pack(fill="both", expand=True)

        # Left: camera panel
        self.video_panel = tk.Frame(content, bg=PANEL, highlightthickness=1, highlightbackground="#263651")
        self.video_panel.pack(side="left", fill="both", expand=True)

        video_header = tk.Frame(self.video_panel, bg=PANEL, padx=16, pady=12)
        video_header.pack(fill="x")
        tk.Label(
            video_header, text="LIVE CAMERA", bg=PANEL, fg=TEXT,
            font=("Segoe UI", 11, "bold")
        ).pack(side="left")
        tk.Label(
            video_header, text="Show your hand inside the frame", bg=PANEL, fg=MUTED,
            font=("Segoe UI", 9)
        ).pack(side="right")

        self.video_label = tk.Label(
            self.video_panel, text="Starting camera...", bg="#050914", fg=MUTED,
            font=("Segoe UI", 14), bd=0
        )
        self.video_label.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        # Right: dashboard cards
        sidebar = tk.Frame(content, bg=BG, width=340)
        sidebar.pack(side="right", fill="y", padx=(16, 0))
        sidebar.pack_propagate(False)

        current_card = tk.Frame(sidebar, bg=PANEL, padx=16, pady=14)
        current_card.pack(fill="x", pady=(0, 12))
        tk.Label(
            current_card, text="CURRENT GESTURE", bg=PANEL, fg=MUTED,
            font=("Segoe UI", 9, "bold")
        ).pack(anchor="w")
        self.gesture_value = tk.Label(
            current_card, text=self.active_gesture, bg=PANEL, fg=BLUE,
            font=("Segoe UI", 17, "bold"), wraplength=290, justify="left"
        )
        self.gesture_value.pack(anchor="w", pady=(8, 3))
        self.finger_value = tk.Label(
            current_card, text="Fingers detected: 0", bg=PANEL, fg=TEXT,
            font=("Segoe UI", 10)
        )
        self.finger_value.pack(anchor="w")

        stats_card = tk.Frame(sidebar, bg=PANEL, padx=16, pady=13)
        stats_card.pack(fill="x", pady=(0, 12))
        tk.Label(
            stats_card, text="GESTURE STATISTICS", bg=PANEL, fg=TEXT,
            font=("Segoe UI", 10, "bold")
        ).pack(anchor="w")

        total_row = tk.Frame(stats_card, bg=PANEL_LIGHT, padx=10, pady=8)
        total_row.pack(fill="x", pady=(9, 8))
        tk.Label(
            total_row, text="Stable gesture events", bg=PANEL_LIGHT, fg=MUTED,
            font=("Segoe UI", 9)
        ).pack(side="left")
        self.total_value = tk.Label(
            total_row, text="0", bg=PANEL_LIGHT, fg=GREEN,
            font=("Segoe UI", 14, "bold")
        )
        self.total_value.pack(side="right")

        self.stat_value_labels = {}
        stat_names = [
            "OPEN PALM", "FIST", "PEACE", "ONE FINGER",
            "THUMBS UP", "THREE FINGERS", "FOUR FINGERS", "OTHER",
        ]
        for name in stat_names:
            row = tk.Frame(stats_card, bg=PANEL)
            row.pack(fill="x", pady=2)
            tk.Label(
                row, text=name, bg=PANEL, fg=MUTED,
                font=("Segoe UI", 9)
            ).pack(side="left")
            value = tk.Label(
                row, text="0", bg=PANEL, fg=TEXT,
                font=("Segoe UI", 9, "bold")
            )
            value.pack(side="right")
            self.stat_value_labels[name] = value

        history_card = tk.Frame(sidebar, bg=PANEL, padx=12, pady=12)
        history_card.pack(fill="both", expand=True, pady=(0, 12))
        tk.Label(
            history_card, text="RECENT GESTURE HISTORY", bg=PANEL, fg=TEXT,
            font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", pady=(0, 8))
        self.history_list = tk.Listbox(
            history_card, height=8, bg="#0A1222", fg=TEXT,
            selectbackground="#244C80", selectforeground=TEXT,
            font=("Consolas", 9), bd=0, highlightthickness=0,
            activestyle="none"
        )
        self.history_list.pack(fill="both", expand=True)
        tk.Label(
            history_card, text="History records when a gesture stays stable.",
            bg=PANEL, fg=MUTED, font=("Segoe UI", 8), wraplength=300,
            justify="left"
        ).pack(anchor="w", pady=(7, 0))

        buttons = tk.Frame(sidebar, bg=BG)
        buttons.pack(fill="x")
        tk.Button(
            buttons, text="CLEAR HISTORY", command=self.clear_history,
            bg=PANEL_LIGHT, fg=TEXT, activebackground="#263651",
            activeforeground=TEXT, relief="flat", bd=0,
            font=("Segoe UI", 9, "bold"), padx=10, pady=9, cursor="hand2"
        ).pack(side="left", fill="x", expand=True, padx=(0, 6))
        tk.Button(
            buttons, text="EXIT", command=self.on_close,
            bg="#7F1D1D", fg="white", activebackground="#991B1B",
            activeforeground="white", relief="flat", bd=0,
            font=("Segoe UI", 9, "bold"), padx=10, pady=9, cursor="hand2"
        ).pack(side="left", fill="x", expand=True, padx=(6, 0))

    def update_stability(self, gesture, finger_count, now):
        """Wait briefly for a gesture to settle before recording it."""
        if gesture is None:
            if now - self.last_hand_time > 0.7:
                self.active_gesture = "NO HAND DETECTED"
                self.active_count = 0
                self.candidate_gesture = None
                self.last_recorded_gesture = None
            return

        self.last_hand_time = now
        if gesture != self.candidate_gesture:
            self.candidate_gesture = gesture
            self.candidate_since = now

        if now - self.candidate_since >= 0.35:
            self.active_gesture = gesture
            self.active_count = finger_count
            if gesture != self.last_recorded_gesture:
                self.record_gesture(gesture, finger_count)
                self.last_recorded_gesture = gesture

    def record_gesture(self, gesture, finger_count):
        self.total_events += 1
        self.gesture_counts[gesture] += 1
        self.total_value.config(text=str(self.total_events))

        visible_names = {
            "OPEN PALM", "FIST", "PEACE", "ONE FINGER",
            "THUMBS UP", "THREE FINGERS", "FOUR FINGERS",
        }
        for name, label in self.stat_value_labels.items():
            if name == "OTHER":
                amount = sum(
                    count for key, count in self.gesture_counts.items()
                    if key not in visible_names
                )
            else:
                amount = self.gesture_counts.get(name, 0)
            label.config(text=str(amount))

        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        finger_word = "finger" if finger_count == 1 else "fingers"
        self.history_list.insert(
            0, f"{timestamp[-8:]} | {gesture} | {finger_count} {finger_word}"
        )
        while self.history_list.size() > 20:
            self.history_list.delete(tk.END)

    def update_frame(self):
        if self.closed:
            return

        now = time.monotonic()
        success, frame = self.camera.read()
        if not success:
            self.status_value.config(text="● CAMERA FRAME ERROR", fg=RED)
            self.root.after(80, self.update_frame)
            return

        # Mirror the webcam for a natural selfie-style view.
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((now - self.started_at) * 1000)
        result = self.detector.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            # Draw all detected hands, and use the first for the dashboard.
            first_gesture = None
            first_count = 0
            for hand_number, hand in enumerate(result.hand_landmarks):
                draw_hand(frame, hand)
                hand_label = "Right"
                if hand_number < len(result.handedness):
                    categories = result.handedness[hand_number]
                    if categories:
                        hand_label = categories[0].category_name

                # Use the trained ML model as the main predictor, then cross-check
                # closely related finger-count classes with landmark geometry.
                rule_gesture, finger_count = recognize_gesture(hand, hand_label)
                features = extract_features(hand, hand_label)
                gesture = "UNCERTAIN"
                confidence = 0.0
                correction_applied = False

                if features is not None:
                    probabilities = self.classifier.predict_proba([features])[0]
                    best_index = int(np.argmax(probabilities))
                    confidence = float(probabilities[best_index])
                    predicted_label = str(self.classifier.classes_[best_index])
                    gesture = predicted_label if confidence >= 0.50 else "UNCERTAIN"

                    # The current dataset has sometimes confused PEACE (2 fingers)
                    # with THREE FINGERS. For finger-count classes, prefer a clear
                    # matching landmark-rule result so the label and count agree.
                    count_classes = {
                        "ONE FINGER", "PEACE", "THREE FINGERS", "FOUR FINGERS"
                    }
                    if (
                        predicted_label in count_classes
                        and rule_gesture in count_classes
                    ):
                        gesture = rule_gesture
                        correction_applied = gesture != predicted_label
                    elif (
                        gesture == "UNCERTAIN"
                        and rule_gesture in count_classes
                    ):
                        gesture = rule_gesture
                        correction_applied = True

                if hand_number == 0:
                    first_gesture, first_count = gesture, finger_count

                if correction_applied:
                    display_text = f"{gesture} | LANDMARK CHECK (ML {confidence:.0%})"
                else:
                    display_text = f"{gesture} ({confidence:.0%})"

                cv2.putText(
                    frame, display_text, (18, 38 + hand_number * 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (70, 230, 145), 2,
                    cv2.LINE_AA
                )

            self.update_stability(first_gesture, first_count, now)
        else:
            cv2.putText(
                frame, "Show your hand", (18, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 110, 255), 2,
                cv2.LINE_AA
            )
            self.update_stability(None, 0, now)

        self.gesture_value.config(text=self.active_gesture)
        self.finger_value.config(text=f"Fingers detected: {self.active_count}")
        self.status_value.config(text="● CAMERA LIVE", fg=GREEN)

        # Convert the annotated frame into a Tkinter image.
        display_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(display_rgb)
        max_width, max_height = 860, 650
        scale = min(max_width / image.width, max_height / image.height)
        new_size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image=image)
        self.video_label.configure(image=self.photo, text="")

        self.root.after(15, self.update_frame)

    def clear_history(self):
        self.history_list.delete(0, tk.END)

    def on_close(self):
        if self.closed:
            return
        self.closed = True
        camera = getattr(self, "camera", None)
        detector = getattr(self, "detector", None)
        if camera is not None:
            camera.release()
        if detector is not None:
            detector.close()
        cv2.destroyAllWindows()
        self.root.destroy()


def main():
    root = tk.Tk()
    try:
        HandGestureApp(root)
    except Exception as error:
        messagebox.showerror("Hand Gesture AI", str(error))
        print(f"Error: {error}")
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
