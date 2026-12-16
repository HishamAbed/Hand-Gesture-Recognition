from pathlib import Path
import json
import joblib
from sklearn.ensemble import RandomForestClassifier
from dataset_loader import load_dataset
from evaluation import evaluate_model

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODEL_DIR / "hand_gesture_model.joblib"
METRICS_PATH = MODEL_DIR / "evaluation.json"

def main():
    print("Loading and extracting image features...")
    X_train, X_test, y_train, y_test = load_dataset()
    print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"Gesture classes: {sorted(set(y_train))}")
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    print("Training Random Forest...")
    model.fit(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Evaluation saved to: {METRICS_PATH}")

if __name__ == "__main__":
    main()
