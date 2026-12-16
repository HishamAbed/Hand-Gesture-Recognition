from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from preprocessing import preprocess_image
from feature_extraction import extract_features

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "data" / "raw"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def load_dataset(test_size=0.2, random_state=42):
    features, labels = [], []
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR}")
    class_dirs = sorted(p for p in DATASET_DIR.iterdir() if p.is_dir())
    for class_dir in class_dirs:
        images = [p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
        if len(images) < 5:
            print(f"Skipping {class_dir.name}: collect at least 5 images, found {len(images)}")
            continue
        for image_path in images:
            try:
                image = preprocess_image(image_path)
                features.append(extract_features(image))
                labels.append(class_dir.name)
            except (ValueError, cv2.error) as exc:
                print(f"Skipping {image_path}: {exc}")
    if not features:
        raise ValueError("No usable images found. Collect at least 5 images per gesture class.")
    unique, counts = np.unique(labels, return_counts=True)
    if len(unique) < 2:
        raise ValueError("At least two gesture classes with images are required.")
    if counts.min() < 5:
        raise ValueError("Each class needs at least 5 usable images for a stratified train/test split.")
    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
