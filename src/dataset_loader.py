from pathlib import Path

import cv2
import numpy as np

from src.config import DATASET_DIR, SUPPORTED_EXTENSIONS
from src.feature_extraction import extract_features


def load_dataset(dataset_dir=DATASET_DIR):
    """Load image folders and extract features for every image."""
    dataset_dir = Path(dataset_dir)

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_dir}"
        )

    features = []
    labels = []
    file_paths = []

    class_dirs = sorted(
        folder for folder in dataset_dir.iterdir()
        if folder.is_dir()
    )

    if not class_dirs:
        raise ValueError("No gesture class folders found")

    for class_dir in class_dirs:
        image_paths = sorted(
            path for path in class_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        print(f"Loading {class_dir.name}: {len(image_paths)} images")

        for image_path in image_paths:
            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Skipping unreadable image: {image_path}")
                continue

            try:
                vector = extract_features(image)
            except Exception as error:
                print(f"Skipping {image_path}: {error}")
                continue

            features.append(vector)
            labels.append(class_dir.name)
            file_paths.append(str(image_path))

    if not features:
        raise ValueError("No valid images were loaded")

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)

    print("\nDataset loaded successfully")
    print(f"Total images: {len(X)}")
    print(f"Number of classes: {len(set(y))}")
    print(f"Feature vector size: {X.shape[1]}")

    return X, y, file_paths


if __name__ == "__main__":
    X, y, paths = load_dataset()