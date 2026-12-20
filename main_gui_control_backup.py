import cv2
import ctypes
import os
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


# -------------------- Geometric gesture classification --------------------
def landmark_distance(a, b):
    """Return 3D distance between two normalized MediaPipe landmarks."""
    return math.sqrt(
        (a.x - b.x) ** 2 +
        (a.y - b.y) ** 2 +
        (a.z - b.z) ** 2
    )


def joint_angle(a, b, c):
    """Return angle ABC in degrees from 3D landmark coordinates."""
    ba = (a.x - b.x, a.y - b.y, a.z - b.z)
    bc = (c.x - b.x, c.y - b.y, c.z - b.z)
    dot = sum(x * y for x, y in zip(ba, bc))
    norm_ba = math.sqrt(sum(x * x for x in ba))
    norm_bc = math.sqrt(sum(x * x for x in bc))
    if norm_ba == 0 or norm_bc == 0:
        return 0.0
    cosine = max(-1.0, min(1.0, dot / (norm_ba * norm_bc)))
    return math.degrees(math.acos(cosine))


def recognize_gesture(hand, hand_label=None):
    """Estimate common gestures using hand-landmark geometry.

    These rules complement the trained ML classifier. They are approximations,
    so lighting, camera angle, hand rotation, and hand size can affect results.
    """
    # Index, middle, ring and little finger: MCP, PIP, DIP, TIP.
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

    # Approximate thumb extension by comparing distances to the index base.
    thumb_tip_to_index_base = landmark_distance(hand[4], hand[5])
    thumb_joint_to_index_base = landmark_distance(hand[3], hand[5])
    thumb = (
        thumb_tip_to_index_base > thumb_joint_to_index_base * 1.12
        and thumb_tip_to_index_base > landmark_distance(hand[0], hand[9]) * 0.45
    )

    # Thumb points upward and the other fingers are curled.
    thumbs_up = (
        hand[4].y < hand[3].y < hand[2].y
        and not any(fingers)
    )
    if thumbs_up:
        return "THUMBS UP", 1

    # OK sign: thumb and index tips are close while the other fingers extend.
    tip_distance = landmark_distance(hand[4], hand[8])
    palm_size = landmark_distance(hand[0], hand[9])
    if palm_size > 0 and tip_distance < 0.28 * palm_size and middle and ring and little:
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
    """Draw landmark connections and points on an OpenCV image."""
    height, width = frame.shape[:2]

    for start, end in CONNECTIONS:
        x1, y1 = int(hand[start].x * width), int(hand[start].y * height)
        x2, y2 = int(hand[end].x * width), int(hand[end].y * height)
        cv2.line(frame, (x1, y1), (x2, y2), (70, 220, 130), 2)

    for point in hand:
        x, y = int(point.x * width), int(point.y * height)
        cv2.circle(frame, (x, y), 5, (70, 100, 255), -1)


# -------------------- Optional computer controls --------------------
# Controls are OFF initially. Keys go to whichever window has keyboard focus.
GESTURE_KEYS = {
    "PEACE": (0x27, "Right arrow — next slide"),
    "ONE FINGER": (0x25, "Left arrow — previous slide"),
    "OPEN PALM": (0x20, "Space — advance slide / media play-pause"),
    "FIST": (0x1B, "Escape — exit PowerPoint Slide Show"),
    "I LOVE YOU": (0x42, "B — toggle black screen in PowerPoint"),
    "OK SIGN": (0x0D, "Enter — confirm / advance in supported apps"),
    "THUMBS UP": (0xAF, "Volume up"),
    "FOUR FINGERS": (0xAE, "Volume down"),
    "THREE FINGERS": (0xB3, "Media play/pause"),
    "ROCK": (0xB0, "Next media track"),
    "CALL ME": (0xB1, "Previous media track"),
}

# Only slide navigation repeats while the same pose is held.
REPEAT_WHILE_HELD = {"PEACE", "ONE FINGER"}
SLIDE_REPEAT_SECONDS = 0.85
MIN_ACTION_INTERVAL = 0.18


def press_virtual_key(vk):
    """Press and release a virtual key on Windows."""
    if os.name != "nt":
        return False

    user32 = ctypes.windll.user32
    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_KEYUP = 0x0002
    extended_keys = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28}
    flags = KEYEVENTF_EXTENDEDKEY if vk in extended_keys else 0

    user32.keybd_event(vk, 0, flags, 0)
    time.sleep(0.04)
    user32.keybd_event(vk, 0, flags | KEYEVENTF_KEYUP, 0)
    return True


def draw_banner(frame, text, baseline_y=42,
                text_color=(245, 250, 255), border_color=(70, 230, 145)):
    """Draw a high-contrast label over the webcam image."""
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.86
    thickness = 2
    max_text_width = max(120, frame.shape[1] - 42)

    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    while text_width > max_text_width and font_scale > 0.48:
        font_scale -= 0.04
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )

    x = 14
    y = max(text_height + 12, baseline_y)
    top = max(8, y - text_height - baseline - 10)
    bottom = min(frame.shape[0] - 8, y + 9)
    right = min(frame.shape[1] - 8, x + text_width + 24)

    cv2.rectangle(frame, (x, top), (right, bottom), (12, 20, 34), -1)
    cv2.rectangle(frame, (x, top), (right, bottom), border_color, 2)
    cv2.putText(
        frame, text, (x + 12, y), font, font_scale,
        text_color, thickness, cv2.LINE_AA
    )


# -------------------- GUI application --------------------
class HandGestureApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Hand Gesture AI | Gesture-Controlled Computer")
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
        self.controls_enabled = False
        self.controls_armed = False
        self.last_action_time = 0.0
        self.last_action_gesture = None
        self.last_action_text = "Controls are OFF"

        self.camera = None
        self.detector = None
        self.classifier = None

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
            self.detector = None
            self.camera.release()
            self.camera = None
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
            text="Custom-trained ML + landmark checks • Gesture history • Faster controls",
            bg=BG, fg=MUTED, font=("Segoe UI", 10)
        ).pack(anchor="w", pady=(3, 0))

        self.status_value = tk.Label(
            header, text="● CAMERA STARTING", bg=BG, fg=BLUE,
            font=("Segoe UI", 10, "bold")
        )
        self.status_value.pack(side="right", padx=(12, 4))
        self.controls_button = tk.Button(
            header, text="CONTROLS: OFF", command=self.toggle_controls,
            bg=PANEL_LIGHT, fg=TEXT, activebackground="#263651",
            activeforeground=TEXT, relief="flat", bd=0,
            font=("Segoe UI", 9, "bold"), padx=12, pady=8, cursor="hand2"
        )
        self.controls_button.pack(side="right", padx=(8, 8))

        # Main content layout
        content = tk.Frame(self.root, bg=BG, padx=20, pady=0)
        content.pack(fill="both", expand=True)

        self.video_panel = tk.Frame(
            content, bg=PANEL, highlightthickness=1,
            highlightbackground="#263651"
        )
        self.video_panel.pack(side="left", fill="both", expand=True)

        video_header = tk.Frame(self.video_panel, bg=PANEL, padx=16, pady=12)
        video_header.pack(fill="x")
        tk.Label(
            video_header, text="LIVE CAMERA", bg=PANEL, fg=TEXT,
            font=("Segoe UI", 11, "bold")
        ).pack(side="left")
        tk.Label(
            video_header, text="Show your hand inside the frame", bg=PANEL,
            fg=MUTED, font=("Segoe UI", 9)
        ).pack(side="right")

        self.video_label = tk.Label(
            self.video_panel, text="Starting camera...", bg="#050914",
            fg=MUTED, font=("Segoe UI", 14), bd=0
        )
        self.video_label.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        # Right-side dashboard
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
            font=("Segoe UI", 20, "bold"), wraplength=290, justify="left"
        )
        self.gesture_value.pack(anchor="w", pady=(8, 3))
        self.finger_value = tk.Label(
            current_card, text="Fingers detected: 0", bg=PANEL, fg=TEXT,
            font=("Segoe UI", 10)
        )
        self.finger_value.pack(anchor="w")
        self.action_value = tk.Label(
            current_card, text="Computer actions: OFF", bg=PANEL, fg=MUTED,
            font=("Segoe UI", 9), wraplength=290, justify="left"
        )
        self.action_value.pack(anchor="w", pady=(8, 0))
        self.action_help = tk.Label(
            current_card,
            text="Enable controls, switch to PowerPoint/media app, then show a gesture.",
            bg=PANEL, fg=MUTED, font=("Segoe UI", 8), wraplength=290,
            justify="left"
        )
        self.action_help.pack(anchor="w", pady=(4, 0))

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

        stat_names = [
            "OPEN PALM", "FIST", "PEACE", "ONE FINGER",
            "THUMBS UP", "THREE FINGERS", "FOUR FINGERS", "OTHER",
        ]
        self.stat_value_labels = {}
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

    def toggle_controls(self):
        """Enable/disable hotkeys; arm only after the hand leaves the frame."""
        self.controls_enabled = not self.controls_enabled
        if self.controls_enabled:
            self.controls_armed = False
            self.last_action_gesture = None
            self.controls_button.config(
                text="CONTROLS: ON", bg=GREEN, fg="#052016",
                activebackground="#6EE7B7", activeforeground="#052016"
            )
            self.action_value.config(
                text="Controls ON — move hand out of frame to arm", fg=GREEN
            )
            self.last_action_text = "Waiting for hand release to arm controls"
            self.action_help.config(
                text="After enabling: switch to PowerPoint/media app, keep your hand out of camera view for 1 second, then show one gesture."
            )
            messagebox.showinfo(
                "Gesture Controls Enabled",
                "Gesture controls are ON but not armed yet.\n\n"
                "1. Click OK.\n"
                "2. Switch to PowerPoint Slide Show (F5) or your media app.\n"
                "3. Keep your hand out of the webcam view for about 1 second.\n"
                "4. Show a gesture to send its key.\n\n"
                "PEACE: next slide (repeats while held)\n"
                "ONE FINGER: previous slide (repeats while held)\n"
                "OPEN PALM: Space / advance slide\n"
                "FIST: Escape / exit PowerPoint Slide Show\n"
                "I LOVE YOU: B / toggle black screen in PowerPoint\n"
                "OK SIGN: Enter\n"
                "THUMBS UP / FOUR FINGERS: volume up/down\n"
                "THREE FINGERS: media play/pause\n"
                "ROCK / CALL ME: next/previous media track\n\n"
                "Keys go to the currently focused application. To stop, return here and turn Controls OFF."
            )
        else:
            self.controls_armed = False
            self.controls_button.config(
                text="CONTROLS: OFF", bg=PANEL_LIGHT, fg=TEXT,
                activebackground="#263651", activeforeground=TEXT
            )
            self.action_value.config(text="Computer actions: OFF", fg=MUTED)
            self.action_help.config(
                text="Controls are disabled. Enable only when you are ready to control another app."
            )
            self.last_action_text = "Controls are OFF"
            self.last_action_gesture = None

    def execute_gesture_action(self, gesture, now):
        """Send keyboard shortcuts; only slide keys repeat when held."""
        if not self.controls_enabled or not self.controls_armed:
            return
        if gesture not in GESTURE_KEYS:
            return

        same_gesture = gesture == self.last_action_gesture
        if same_gesture:
            if gesture not in REPEAT_WHILE_HELD:
                return
            if now - self.last_action_time < SLIDE_REPEAT_SECONDS:
                return
        elif now - self.last_action_time < MIN_ACTION_INTERVAL:
            return

        virtual_key, description = GESTURE_KEYS[gesture]
        try:
            ok = press_virtual_key(virtual_key)
            if ok:
                suffix = " (hold to repeat)" if gesture in REPEAT_WHILE_HELD else ""
                self.last_action_text = f"Action: {gesture} -> {description}{suffix}"
                self.action_value.config(text=self.last_action_text, fg=GREEN)
                self.last_action_time = now
                self.last_action_gesture = gesture
        except Exception as error:
            self.controls_enabled = False
            self.controls_armed = False
            self.controls_button.config(
                text="CONTROLS: OFF", bg=PANEL_LIGHT, fg=TEXT,
                activebackground="#263651", activeforeground=TEXT
            )
            self.action_value.config(text="Computer actions: OFF", fg=RED)
            messagebox.showerror("Gesture Control Error", str(error))

    def update_stability(self, gesture, finger_count, now):
        """Wait for a stable pose before recording it or executing its action."""
        if gesture is None:
            if now - self.last_hand_time > 0.7:
                self.active_gesture = "NO HAND DETECTED"
                self.active_count = 0
                self.candidate_gesture = None
                self.last_recorded_gesture = None
                self.last_action_gesture = None
                if self.controls_enabled and not self.controls_armed:
                    self.controls_armed = True
                    self.last_action_text = "Controls armed — show a gesture"
                    self.action_value.config(text=self.last_action_text, fg=GREEN)
            return

        self.last_hand_time = now
        if gesture != self.candidate_gesture:
            self.candidate_gesture = gesture
            self.candidate_since = now

        if now - self.candidate_since >= 0.22:
            self.active_gesture = gesture
            self.active_count = finger_count
            if gesture != self.last_recorded_gesture:
                self.record_gesture(gesture, finger_count)
                self.last_recorded_gesture = gesture
            self.execute_gesture_action(gesture, now)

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

        # Mirror the video for a natural selfie-style display.
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )
        timestamp_ms = int((now - self.started_at) * 1000)
        result = self.detector.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            first_gesture = None
            first_count = 0

            for hand_number, hand in enumerate(result.hand_landmarks):
                draw_hand(frame, hand)
                hand_label = "Right"
                if hand_number < len(result.handedness):
                    categories = result.handedness[hand_number]
                    if categories:
                        hand_label = categories[0].category_name

                rule_gesture, finger_count = recognize_gesture(hand, hand_label)
                features = extract_features(hand, hand_label)
                gesture = "UNCERTAIN"
                confidence = 0.0
                correction_applied = False
                predicted_label = "UNCERTAIN"

                if features is not None:
                    probabilities = self.classifier.predict_proba([features])[0]
                    best_index = int(np.argmax(probabilities))
                    confidence = float(probabilities[best_index])
                    predicted_label = str(self.classifier.classes_[best_index])
                    gesture = predicted_label if confidence >= 0.50 else "UNCERTAIN"

                    # Include OPEN PALM so its rule-based result can correct an
                    # ML prediction of FOUR FINGERS, and vice versa.
                    count_classes = {
                        "ONE FINGER",
                        "PEACE",
                        "THREE FINGERS",
                        "FOUR FINGERS",
                        "OPEN PALM",
                    }

                    # Poses not included in the original ML training classes
                    # are handled by landmark geometry.
                    rule_only_gestures = {
                        "OK SIGN", "I LOVE YOU", "CALL ME", "ROCK"
                    }

                    if rule_gesture in rule_only_gestures:
                        gesture = rule_gesture
                        correction_applied = True
                    elif rule_gesture == "THUMBS UP" and (
                        predicted_label == "THUMBS UP" or confidence < 0.72
                    ):
                        gesture = "THUMBS UP"
                        correction_applied = predicted_label != "THUMBS UP"
                    elif rule_gesture == "FIST" and (
                        predicted_label == "FIST" or confidence < 0.72
                    ):
                        gesture = "FIST"
                        correction_applied = predicted_label != "FIST"
                    elif (
                        predicted_label in count_classes
                        and rule_gesture in count_classes
                    ):
                        gesture = rule_gesture
                        correction_applied = gesture != predicted_label
                    elif gesture == "UNCERTAIN" and rule_gesture in count_classes:
                        gesture = rule_gesture
                        correction_applied = True
                    elif gesture == "UNCERTAIN" and rule_gesture in {
                        "FIST", "THUMBS UP"
                    }:
                        gesture = rule_gesture
                        correction_applied = True

                if hand_number == 0:
                    first_gesture, first_count = gesture, finger_count

                if correction_applied:
                    display_text = f"{gesture} | LANDMARK CHECK (ML {confidence:.0%})"
                else:
                    display_text = f"{gesture} ({confidence:.0%})"

                draw_banner(
                    frame,
                    display_text,
                    baseline_y=42 + hand_number * 48,
                    text_color=(245, 255, 250),
                    border_color=(70, 230, 145),
                )

            self.update_stability(first_gesture, first_count, now)
        else:
            draw_banner(
                frame,
                "SHOW YOUR HAND",
                baseline_y=42,
                text_color=(255, 255, 255),
                border_color=(80, 130, 255),
            )
            self.update_stability(None, 0, now)

        self.gesture_value.config(text=self.active_gesture)
        self.finger_value.config(text=f"Fingers detected: {self.active_count}")
        self.status_value.config(text="● CAMERA LIVE", fg=GREEN)

        # Convert the annotated frame into a Tkinter-compatible image.
        display_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(display_rgb)
        max_width, max_height = 860, 650
        scale = min(max_width / image.width, max_height / image.height)
        new_size = (
            max(1, int(image.width * scale)),
            max(1, int(image.height * scale)),
        )
        image = image.resize(new_size, Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image=image)
        self.video_label.configure(image=self.photo, text="")

        self.root.after(15, self.update_frame)

    def clear_history(self):
        """Clear the visible history and reset its related statistics."""
        self.history_list.delete(0, tk.END)
        self.gesture_counts.clear()
        self.total_events = 0
        self.total_value.config(text="0")
        for label in self.stat_value_labels.values():
            label.config(text="0")
        self.last_recorded_gesture = None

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
