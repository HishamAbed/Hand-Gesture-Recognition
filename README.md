# Hand Gesture Recognition

A computer-vision project for recognizing hand gestures from image data.

## Repository structure

- `app/` — application entry point and interface.
- `src/` — data preparation, feature extraction, model training, prediction, and evaluation modules.
- `data/raw/` — input images organized into one folder per gesture class.
- `data/processed/` — generated datasets and intermediate outputs.

## Dataset format

Place images for each gesture in its own folder under `data/raw/`. The folder name is used as the class label. For example:

```text
data/raw/
  open_palm/
  fist/
  thumbs_up/
```

Add representative images for every gesture you want the model to recognize. Classes without training images cannot be learned.

## Workflow

1. Collect and organize labeled gesture images.
2. Preprocess images and extract features.
3. Train a classifier using the training split.
4. Evaluate it on held-out data.
5. Run prediction on new images or a live camera feed.

## Status

The repository is being prepared for a reproducible end-to-end workflow. Training, evaluation, prediction, and the application entry point must be implemented and tested against a multi-class dataset before the project can be considered runnable. No accuracy or supported gesture count is claimed until measured through evaluation.
