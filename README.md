# Hand Gesture Recognition

A computer-vision project that classifies hand gestures from images using Histogram of Oriented Gradients (HOG) features and a Random Forest classifier.

## Requirements

- Python 3.9 or newer
- A webcam for image collection and live prediction

## Setup

From the repository root:

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Collect gesture images

Run:

```bash
python src/collect_dataset.py
```

Enter a class name such as `open_palm`, `fist`, or `thumbs_up`. Press **SPACE** to save an image and **Q** to finish. Repeat for every gesture class.

Collect at least 5 images per class to make a training split possible; substantially more varied images are recommended. Vary hand position, distance, lighting, and background. The class folder is created automatically under `data/raw/`.

## Train and evaluate

From the repository root:

```bash
python src/train.py
```

The script extracts HOG features, trains a Random Forest, evaluates it on a held-out test split, and saves:

- `models/hand_gesture_model.joblib`
- `models/evaluation.json`

## Run live webcam prediction

```bash
python app/main.py
```

Press **Q** in the camera window to exit. If the default camera is not available, try:

```bash
python src/predict.py --camera 1
```

## Repository layout

- `app/` — application entry point.
- `src/` — image collection, preprocessing, HOG feature extraction, training, evaluation, and prediction.
- `data/raw/<gesture_name>/` — labeled source images (not committed to Git).
- `models/` — generated trained model and evaluation report (not committed to Git).

## Important notes

- The model can only recognize gesture classes for which you collect training images.
- The repository does not include a ready-trained model or a complete multi-class image dataset. Collect the data and train the model before starting webcam prediction.
- Accuracy depends on the quality, quantity, and variety of the collected images. Use the generated evaluation report rather than assuming a target accuracy.
