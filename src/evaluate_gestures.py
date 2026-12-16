
import csv
import time
from pathlib import Path

import cv2
import joblib
import numpy as np

from src.hand_landmarks import HandTracker


MODEL_FILE = "models/best_landmark_model.joblib"
LANDMARK_FILE = "models/hand_landmarker.task"
OUTPUT_FILE = Path("data/real/evaluation_results.csv")

GESTURES = [
    "open_palm", "fist", "one", "two", "three",
    "four", "five", "thumbs_up", "thumbs_down",
    "ok", "peace", "rock", "call_me", "stop",
    "point_left",
]

SAMPLES_PER_GESTURE = 30
CAPTURE_INTERVAL = 0.3


def extract_landmarks(hand_landmarks):
    wrist = hand_landmarks[0]
    middle_mcp = hand_landmarks[9]

    scale = (
        (middle_mcp.x - wrist.x) ** 2
        + (middle_mcp.y - wrist.y) ** 2
        + (middle_mcp.z - wrist.z) ** 2
    ) ** 0.5

    if scale < 1e-6:
        return None

    features = []

    for landmark in hand_landmarks:
        features.extend([
            (landmark.x - wrist.x) / scale,
            (landmark.y - wrist.y) / scale,
            (landmark.z - wrist.z) / scale,
        ])

    return features


def main():
    saved = joblib.load(MODEL_FILE)
    model = saved["model"]

    tracker = HandTracker(LANDMARK_FILE)
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not open webcam.")
        tracker.close()
        return

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    try:
        with OUTPUT_FILE.open(
            "a", newline="", encoding="utf-8"
        ) as csv_file:

            writer = csv.writer(csv_file)

            if OUTPUT_FILE.stat().st_size == 0:
                writer.writerow([
                    "actual_gesture",
                    "predicted_gesture",
                    "confidence",
                    "correct",
                ])

            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            print("\nGesture evaluation started.")
            print("Press Q in the camera window to stop.")

            for actual in GESTURES:
                print(f"\nPrepare: {actual}")
                input("Press ENTER when your hand is ready...")

                total = 0
                correct = 0
                last_capture = 0.0
                start = time.monotonic()

                while total < SAMPLES_PER_GESTURE:
                    success, frame = camera.read()

                    if not success:
                        print("Camera read error.")
                        return

                    frame = cv2.flip(frame, 1)

                    timestamp_ms = time.monotonic_ns() // 1_000_000

                    result = tracker.detect(frame, timestamp_ms)
                    frame = tracker.draw(frame, result)

                    now = time.monotonic()

                    if (
                        result.hand_landmarks
                        and now - last_capture >= CAPTURE_INTERVAL
                    ):
                        features = extract_landmarks(
                            result.hand_landmarks[0]
                        )

                        if features is not None:
                            sample = np.array(
                                features, dtype=np.float32
                            ).reshape(1, -1)

                            prediction = model.predict(sample)[0]

                            confidence = float(
                                np.max(model.predict_proba(sample)[0])
                            )

                            is_correct = prediction == actual

                            total += 1
                            correct += int(is_correct)
                            last_capture = now

                            writer.writerow([
                                actual,
                                prediction,
                                round(confidence, 4),
                                is_correct,
                            ])
                            csv_file.flush()

                    accuracy = correct / total * 100 if total else 0

                    cv2.putText(
                        frame,
                        f"Actual: {actual}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2,
                    )

                    cv2.putText(
                        frame,
                        f"Samples: {total}/{SAMPLES_PER_GESTURE}",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )

                    cv2.putText(
                        frame,
                        f"Accuracy: {accuracy:.1f}%",
                        (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 0),
                        2,
                    )

                    cv2.imshow("Gesture Evaluation", frame)

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("\nEvaluation stopped by user.")
                        return

                print(
                    f"{actual}: {correct}/{total} "
                    f"({accuracy:.1f}%)"
                )

            print("\nAll gestures evaluated!")
            print(f"Results saved to: {OUTPUT_FILE}")

    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()
        print("Camera resources released.")


if __name__ == "__main__":
    main()


