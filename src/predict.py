from pathlib import Path
import argparse
import cv2
import joblib
from preprocessing import preprocess_array
from feature_extraction import extract_features

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "hand_gesture_model.joblib"

def predict_frame(model, frame):
    processed = preprocess_array(frame)
    features = extract_features(processed).reshape(1, -1)
    label = str(model.predict(features)[0])
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(model.predict_proba(features).max())
    return label, confidence

def run_camera(camera_index=0):
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run: python src/train.py")
    model = joblib.load(MODEL_PATH)
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}.")
    print("Camera started. Press Q to quit.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a camera frame.")
                break
            frame = cv2.flip(frame, 1)
            try:
                label, confidence = predict_frame(model, frame)
                text = label if confidence is None else f"{label} ({confidence:.0%})"
                cv2.putText(frame, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            except Exception as exc:
                cv2.putText(frame, f"Prediction error: {exc}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.imshow("Hand Gesture Recognition - Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description="Predict hand gestures using the webcam.")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    args = parser.parse_args()
    run_camera(args.camera)

if __name__ == "__main__":
    main()
