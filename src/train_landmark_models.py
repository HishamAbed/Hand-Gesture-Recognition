
import csv
from pathlib import Path
from collections import Counter

import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# Use original real data, NOT the duplicated balanced file
DATA_FILE = Path("data/real/gesture_landmarks.csv")

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

X = []
y = []

with DATA_FILE.open("r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    feature_columns = [
        f"{axis}{i}"
        for i in range(21)
        for axis in ("x", "y", "z")
    ]

    for row in reader:
        X.append([float(row[col]) for col in feature_columns])
        y.append(row["gesture"])

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("=" * 50)
print("REAL HAND GESTURE MODEL TRAINING")
print("=" * 50)
print(f"Original dataset shape: {X.shape}")
print(f"Number of gestures: {len(np.unique(y))}")

# Split the original dataset BEFORE balancing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining counts BEFORE balancing:")
for gesture, count in sorted(Counter(y_train).items()):
    print(f"{gesture}: {count}")

# Balance training data only
rng = np.random.default_rng(42)
target_count = max(Counter(y_train).values())

balanced_indices = []

for gesture in sorted(np.unique(y_train)):
    class_indices = np.where(y_train == gesture)[0]

    selected_indices = rng.choice(
        class_indices,
        size=target_count,
        replace=True
    )

    balanced_indices.extend(selected_indices)

# Shuffle balanced training indices
balanced_indices = np.array(balanced_indices)
rng.shuffle(balanced_indices)

X_train_balanced = X_train[balanced_indices]
y_train_balanced = y_train[balanced_indices]

print("\nTraining counts AFTER balancing:")
for gesture, count in sorted(Counter(y_train_balanced).items()):
    print(f"{gesture}: {count}")

print(f"\nBalanced training shape: {X_train_balanced.shape}")
print(f"Testing shape (untouched): {X_test.shape}")

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            class_weight="balanced"
        ))
    ]),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(n_neighbors=5))
    ])
}

results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")

    model.fit(X_train_balanced, y_train_balanced)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")

    results[name] = {
        "model": model,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

best_name = max(
    results,
    key=lambda name: results[name]["macro_f1"]
)

best_model = results[best_name]["model"]

if hasattr(best_model, "classes_"):
    model_classes = best_model.classes_
else:
    model_classes = best_model.named_steps["classifier"].classes_

joblib.dump(
    {
        "model": best_model,
        "classes": model_classes,
        "feature_columns": feature_columns
    },
    MODEL_DIR / "best_landmark_model.joblib"
)

print("\n" + "=" * 50)
print(f"BEST MODEL: {best_name}")
print(f"Accuracy: {results[best_name]['accuracy']:.4f}")
print(f"Macro F1: {results[best_name]['macro_f1']:.4f}")
print("=" * 50)

print("\nClassification Report:")
print(classification_report(
    y_test,
    best_model.predict(X_test),
    zero_division=0
))

print("\nSaved: models/best_landmark_model.joblib")
