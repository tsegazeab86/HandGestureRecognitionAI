# ✋ Hand Gesture Recognition AI

### Real-Time Hand Gesture Recognition and Interaction Using Artificial Intelligence

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![AI](https://img.shields.io/badge/Artificial%20Intelligence-8A2BE2?style=for-the-badge)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-FF6F00?style=for-the-badge)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-00A67E?style=for-the-badge)
![Platform](https://img.shields.io/badge/Platform-Windows-blue?style=for-the-badge)

## 📖 About the Project

**Hand Gesture Recognition AI** is a Python-based computer vision and machine learning project designed to recognize human hand gestures using a camera.

The system analyzes hand movements and landmarks, extracts relevant features, and uses a trained machine learning model to classify gestures.

The project aims to provide an interactive way for users to communicate with computers through hand gestures, reducing the need for traditional keyboard and mouse interactions.

It combines computer vision, hand landmark detection, feature extraction, and machine learning to create an intelligent gesture recognition application.

## ✨ Key Features

- ✋ **Hand Detection:** Detects hands using computer vision technology.
- 🎯 **Hand Landmark Tracking:** Identifies important points on the hand.
- 🤖 **AI Gesture Classification:** Uses a trained machine learning model to recognize gestures.
- 📷 **Real-Time Recognition:** Processes camera input for gesture recognition.
- 🧠 **Feature Extraction:** Extracts hand landmark features for model prediction.
- 📊 **Model Training:** Supports training and evaluating a gesture classification model.
- 🖥️ **Graphical User Interface:** Provides desktop-based interaction.
- 🎮 **Gesture-Based Interaction:** Supports gesture-controlled actions, depending on the selected application mode.
- 📦 **Windows Executable:** Includes scripts for building a Windows executable.

## 🛠️ Technologies & Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing and camera handling |
| MediaPipe | Hand landmark detection |
| Scikit-learn | Machine learning and gesture classification |
| NumPy | Numerical computation |
| SciPy | Scientific computing and supporting operations |
| Joblib | Saving and loading trained machine learning models |
| Tkinter / GUI framework | Desktop interface, if used in the selected GUI |
| Git & GitHub | Version control and project hosting |

## 🧠 How It Works

The system follows a computer vision and machine learning workflow.

```text
Camera Input
     |
     v
Hand Detection
     |
     v
Hand Landmark Detection
     |
     v
Feature Extraction
     |
     v
Machine Learning Model
     |
     v
Gesture Classification
     |
     v
Recognized Gesture / Action
```

### Processing Steps

1. **Camera Input:** Captures real-time video from the webcam.
2. **Hand Detection:** Detects the presence of a hand in the video frame.
3. **Landmark Detection:** Identifies hand landmarks and their positions.
4. **Feature Extraction:** Converts landmark information into numerical features.
5. **Model Prediction:** Passes extracted features to the trained classifier.
6. **Gesture Recognition:** Predicts the corresponding hand gesture.
7. **Interaction:** Displays the recognized gesture or triggers an associated action when supported.

## 📂 Project Structure

```text
HandGestureRecognitionAI/
│
├── main.py
├── main_gui.py
├── main_gui_control.py
├── main_gui_improved.py
├── main_gui_ml.py
├── main_gui_ml_hybrid.py
│
├── main_backup.py
├── main_gui_control_backup.py
│
├── gesture_features.py
├── gesture_classifier.joblib
├── hand_landmarker.task
│
├── collect_data.py
├── check_dataset.py
├── train_model.py
│
├── requirements.txt
├── requirements_ml.txt
│
├── build_windows_exe.bat
├── build_windows_exe_scipy_fix.bat
│
├── hand-gesture-demo.png
├── .gitignore
└── Readme.md
```

## 🚀 Getting Started

Follow these instructions to run the project locally.

### Prerequisites

- Windows 10 or Windows 11.
- Python installed.
- Webcam or built-in camera.
- Git.
- Required Python packages.

### 1. Clone the Repository

```bash
git clone https://github.com/tsegazeab86/HandGestureRecognitionAI.git
```

### 2. Navigate to the Project Directory

```bash
cd HandGestureRecognitionAI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

On Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

For the standard application:

```bash
pip install -r requirements.txt
```

For the machine learning version, if required:

```bash
pip install -r requirements_ml.txt
```

### 6. Run the Application

Choose the appropriate application entry point.

For the main application:

```bash
python main.py
```

For the graphical interface:

```bash
python main_gui.py
```

For the machine learning interface:

```bash
python main_gui_ml.py
```

**Note:** The repository contains multiple application versions. Run the version that matches the functionality you want to use.

## 🧪 Machine Learning Workflow

The repository includes scripts for collecting gesture data, extracting features, training the classifier, and checking the dataset.

### Collect Gesture Data

```bash
python collect_data.py
```

### Check the Dataset

```bash
python check_dataset.py
```

### Train the Model

```bash
python train_model.py
```

The trained classifier is saved as:

```text
gesture_classifier.joblib
```

The application can load this model for gesture prediction.

## 🖥️ Windows Executable

The repository includes Windows batch scripts for packaging the application into an executable.

Available build scripts:

```text
build_windows_exe.bat
build_windows_exe_scipy_fix.bat
```

Run the appropriate script in Windows to build the executable, provided all dependencies and build requirements are installed.

## 📸 Project Demo

![Hand Gesture Recognition AI Demo](hand-gesture-demo.png)

*Add additional screenshots or a demonstration video to showcase real-time hand detection and gesture recognition.*

## 🎯 Applications

Hand gesture recognition technology can be used in:

- Touchless computer interaction.
- Smart presentation control.
- Human-computer interaction (HCI).
- Accessibility applications.
- Educational technology.
- Gesture-controlled systems.
- Interactive computer vision applications.

## 🔮 Future Improvements

Potential future enhancements include:

- Support for additional hand gestures.
- Improved recognition accuracy.
- Better performance in different lighting conditions.
- Two-hand gesture recognition.
- Custom gesture creation.
- Gesture-controlled mouse and keyboard operations.
- Support for additional operating systems.
- Model evaluation and performance analytics.
- Integration with smart home applications.
- Real-time gesture recognition improvements.

## 👨‍💻 Developer

**Tsegaye Mekonen**

Computer Science Student | Full-Stack Web Developer | AI & Computer Vision Enthusiast

📍 Injibara, Ethiopia

- **GitHub:** [@tsegazeab86](https://github.com/tsegazeab86)
- **LinkedIn:** [Tsegaye Mekonen](https://www.linkedin.com/in/tsegish86/)
- **Telegram:** [@Tsegazeab2020](https://t.me/Tsegazeab2020)

## 🎓 Project Information

| Category | Details |
|---|---|
| Project Name | Hand Gesture Recognition AI |
| Project Type | Artificial Intelligence / Computer Vision |
| Programming Language | Python |
| Main Technologies | OpenCV, MediaPipe, Scikit-learn |
| Machine Learning | Gesture Classification |
| Application Type | Desktop Application |
| Target Platform | Windows |

## 📄 License

This project is intended for educational, research, and personal development purposes. A formal open-source license can be added to specify reuse and distribution permissions.

---

<div align="center">

### ⭐ If you find this project interesting, give it a star!

**Built with Python, Computer Vision & Artificial Intelligence ❤️**

</div>
