# Hand Gesture Recognition

A computer vision and machine learning project that recognizes hand gestures using a webcam.

## Project Overview

This project detects hand landmarks from a live camera feed and uses a trained machine learning classifier to recognize hand gestures. The application provides a graphical interface for viewing the camera feed and the predicted gesture.

## Features

- Real-time hand detection using MediaPipe.
- Hand landmark extraction.
- Machine learning-based gesture classification.
- Webcam integration.
- Graphical user interface built with CustomTkinter.
- Support for 15 gesture classes.

## Gesture Classes

The dataset contains 15 classes:

`call_me`, `fist`, `five`, `four`, `ok`, `one`, `open_palm`, `peace`, `point_left`, `rock`, `stop`, `three`, `thumbs_down`, `thumbs_up`, and `two`.

The synthetic image dataset contains 120 images per class, for a total of 1,800 images.

## Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy
- Scikit-learn
- Joblib
- CustomTkinter
- Pillow
- Matplotlib

## Project Structure

```text
Hand-Gesture-Recognition/
├── app/
│   ├── main.py
│   ├── gesture_webcam.py
│   └── webcam.py
├── data/
│   ├── processed/
│   ├── real/
│   └── synthetic/
├── docs/
├── models/
├── notebooks/
├── reports/
├── scripts/
├── src/
│   ├── config.py
│   ├── dataset_loader.py
│   ├── evaluate_gestures.py
│   ├── feature_extraction.py
│   ├── hand_landmarks.py
│   ├── predict.py
│   └── train_landmark_models.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/HishamAbed/Hand-Gesture-Recognition.git
cd Hand-Gesture-Recognition
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Application

From the project root directory, run:

```bash
python -m app.main
```

Make sure your webcam is connected and the required model files are available in the `models/` directory.

## Machine Learning Pipeline

1. Collect or load gesture data.
2. Detect hands and extract landmarks.
3. Prepare the extracted features.
4. Train and evaluate machine learning models.
5. Load the selected trained model.
6. Predict gestures from live webcam input.

## Models

The application uses:

- `hand_landmarker.task` for hand landmark detection.
- `best_landmark_model.joblib` for gesture classification.

## Notes

- Camera access is required for real-time recognition.
- Model files must remain in the expected `models/` directory.
- Run commands from the repository root to ensure Python imports work correctly.

## Project

**GitHub Repository:**  
https://github.com/HishamAbed/Hand-Gesture-Recognition