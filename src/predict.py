
import cv2
import joblib
import numpy as np
from pathlib import Path

from src.feature_extraction import extract_features


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"


def load_model():
    """Load the trained Random Forest model."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. Train the model first."
        )

    return joblib.load(MODEL_PATH)


def predict_gesture(image_path, model=None):
    """
    Predict the hand gesture from an image.

    Returns:
        predicted_class, confidence
    """
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Could not read the input image.")

    if model is None:
        model = load_model()

    # Extract the same features used during training
    features = extract_features(image)

    # Predict gesture
    prediction = model.predict([features])[0]

    # Get prediction confidence when supported
    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([features])[0]
        confidence = float(np.max(probabilities)) * 100

    return prediction, confidence


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Hand Gesture Recognition Prediction"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the input image"
    )

    args = parser.parse_args()

    try:
        model = load_model()
        gesture, confidence = predict_gesture(args.image, model)

        print("\n" + "=" * 40)
        print("HAND GESTURE RECOGNITION")
        print("=" * 40)

        print(f"Predicted Gesture: {gesture}")

        if confidence is not None:
            print(f"Confidence: {confidence:.2f}%")

        print("=" * 40)

    except Exception as error:
        print(f"Error: {error}")
