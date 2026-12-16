
from pathlib import Path
import csv
import joblib
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
)

import matplotlib.pyplot as plt


DATA_FILE = Path("data/processed/gesture_dataset_split.npz")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
CONFUSION_DIR = REPORTS_DIR / "confusion_matrices"


def load_split_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset split not found: {DATA_FILE}. "
            "Run scripts.split_dataset first."
        )

    data = np.load(DATA_FILE, allow_pickle=False)

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    class_names = data["class_names"]

    print("Dataset loaded successfully")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Features: {X_train.shape[1]}")
    print(f"Classes: {len(class_names)}")

    return X_train, X_test, y_train, y_test, class_names


def build_models():
    return {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=10,
                gamma="scale",
                class_weight="balanced",
            )),
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(
                n_neighbors=5,
                weights="distance",
                n_jobs=-1,
            )),
        ]),
    }


def train_and_evaluate():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    CONFUSION_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, class_names = load_split_data()
    models = build_models()

    results = []
    best_model_name = None
    best_f1 = -1

    for model_name, model in models.items():
        print("\n" + "=" * 55)
        print(f"Training {model_name}...")
        print("=" * 55)

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, average="macro", zero_division=0
        )
        recall = recall_score(
            y_test, predictions, average="macro", zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, average="macro", zero_division=0
        )

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-Score : {f1:.4f}")

        report = classification_report(
            y_test,
            predictions,
            labels=class_names,
            target_names=class_names,
            zero_division=0,
        )

        print("\nClassification Report:")
        print(report)

        safe_name = model_name.lower().replace(" ", "_")

        # Save the trained model
        model_path = MODELS_DIR / f"{safe_name}.joblib"
        joblib.dump(model, model_path)

        # Save classification report
        report_path = REPORTS_DIR / f"{safe_name}_report.txt"
        report_path.write_text(report, encoding="utf-8")

        # Save confusion matrix
        display = ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            labels=class_names,
            display_labels=class_names,
            xticks_rotation=90,
            cmap="Blues",
            colorbar=False,
        )

        display.figure_.set_size_inches(13, 11)
        display.ax_.set_title(f"{model_name} - Confusion Matrix")
        display.figure_.tight_layout()

        display.figure_.savefig(
            CONFUSION_DIR / f"{safe_name}_confusion_matrix.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(display.figure_)

        results.append({
            "model": model_name,
            "accuracy": accuracy,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1,
        })

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = model_name
            joblib.dump(model, MODELS_DIR / "best_model.joblib")

    # Save comparison results
    comparison_path = REPORTS_DIR / "model_comparison.csv"

    with comparison_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 55)
    print("MODEL COMPARISON")
    print("=" * 55)

    for result in results:
        print(
            f"{result['model']:15} | "
            f"Accuracy: {result['accuracy']:.4f} | "
            f"F1: {result['f1_macro']:.4f}"
        )

    print("\nBest model:", best_model_name)
    print(f"Best Macro F1-Score: {best_f1:.4f}")
    print(f"Saved best model: {MODELS_DIR / 'best_model.joblib'}")
    print(f"Comparison file: {comparison_path}")
    print(f"Confusion matrices: {CONFUSION_DIR}")


if __name__ == "__main__":
    train_and_evaluate()
