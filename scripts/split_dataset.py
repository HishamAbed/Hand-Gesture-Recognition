
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from src.dataset_loader import load_dataset


def split_dataset():
    print("Loading dataset...")
    X, y, file_paths = load_dataset()

    print("\nSplitting dataset...")

    X_train, X_test, y_train, y_test, paths_train, paths_test = (
        train_test_split(
            X,
            y,
            file_paths,
            test_size=0.20,
            random_state=42,
            stratify=y,
        )
    )

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "gesture_dataset_split.npz"

    np.savez_compressed(
        output_file,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        paths_train=np.asarray(paths_train),
        paths_test=np.asarray(paths_test),
        class_names=np.unique(y),
    )

    print("\nDataset split completed successfully!")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Number of classes: {len(np.unique(y))}")
    print(f"Feature count: {X.shape[1]}")
    print(f"\nSaved to: {output_file}")

    print("\nTraining distribution:")
    for class_name in np.unique(y_train):
        count = np.sum(y_train == class_name)
        print(f"{class_name}: {count}")

    print("\nTesting distribution:")
    for class_name in np.unique(y_test):
        count = np.sum(y_test == class_name)
        print(f"{class_name}: {count}")


if __name__ == "__main__":
    split_dataset()

