
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report


DATA_FILE = Path("data/processed/gesture_dataset_split.npz")
MODEL_FILE = Path("models/random_forest.joblib")


def analyze_errors():
    data = np.load(DATA_FILE, allow_pickle=False)

    X_test = data["X_test"]
    y_test = data["y_test"]
    classes = data["class_names"]

    model = joblib.load(MODEL_FILE)
    predictions = model.predict(X_test)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=classes,
    )

    print("\nCONFUSION MATRIX")
    print("Rows = Actual | Columns = Predicted")
    print("Classes:", list(classes))
    print(matrix)

    print("\nCLASS-BY-CLASS ANALYSIS")

    for index, class_name in enumerate(classes):
        total = matrix[index].sum()
        correct = matrix[index, index]
        incorrect = total - correct
        accuracy = correct / total if total else 0

        errors = matrix[index].copy()
        errors[index] = 0

        if errors.sum() > 0:
            confused_index = np.argmax(errors)
            confused_class = classes[confused_index]
            confused_count = errors[confused_index]
        else:
            confused_class = "None"
            confused_count = 0

        print(f"\nGesture: {class_name}")
        print(f"Correct: {correct}/{total}")
        print(f"Incorrect: {incorrect}")
        print(f"Accuracy: {accuracy:.2%}")
        print(
            f"Most confused with: {confused_class} "
            f"({confused_count} images)"
        )

    print("\nFULL CLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            predictions,
            labels=classes,
            target_names=classes,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    analyze_errors()
