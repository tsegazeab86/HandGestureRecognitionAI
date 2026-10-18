
# Hand Gesture Recognition AI

A real-time hand gesture recognition project built with Python,
OpenCV, and MediaPipe.

## Project Overview

This project uses a webcam to detect a person's hand, track
hand landmarks, and recognize basic hand gestures in real time.

## Features

- Real-time webcam video
- Hand landmark detection and visualization
- Basic gesture classification
- Finger counting
- Visual gesture labels

## Technologies Used

- Python
- OpenCV
- MediaPipe
- Visual Studio Code

## Supported Gestures

- OPEN PALM
- FIST
- PEACE
- ONE FINGER
- THUMBS UP
- Other finger combinations

## Project Structure

```text
HandGestureAI/
├── main.py
├── main_backup.py
├── hand_landmarker.task
└── README.md
```

## Installation

Install Python, then install the required packages:

```bash
python -m pip install opencv-python mediapipe
```

## How to Run

1. Open the project folder in VS Code.
2. Make sure `hand_landmarker.task` is in the project folder.
3. Run:

```bash
python main.py
```

4. Show your hand to the webcam.
5. Press Q to close the application.

## How It Works

OpenCV captures webcam frames. MediaPipe detects the hand
and returns its landmarks. The Python code uses landmark
positions and simple rules to estimate the gesture.

Note: The current gesture classifier is rule-based. It is
not a custom-trained gesture classification model.

## Future Improvements

- Improve gesture classification accuracy
- Add more gestures
- Build a graphical user interface
- Add gesture history and statistics

## Author

Tsega Zeab  
Computer Science Student | Aspiring Full-Stack Developer
