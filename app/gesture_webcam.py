
import cv2
import time
import joblib
import numpy as np

from src.hand_landmarks import HandTracker


LANDMARK_MODEL = "models/hand_landmarker.task"
CLASSIFIER_MODEL = "models/best_landmark_model.joblib"


def extract_landmarks(hand_landmarks):
    """Extract the same 63 normalized features used during training."""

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
    print("=" * 45)
    print("REAL-TIME HAND GESTURE RECOGNITION")
    print("=" * 45)

    # Load trained gesture classifier.
    saved_model = joblib.load(CLASSIFIER_MODEL)
    model = saved_model["model"]

    # Load MediaPipe hand tracker.
    tracker = HandTracker(LANDMARK_MODEL)

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not open webcam.")
        tracker.close()
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    start_time = time.monotonic()

    print("Webcam started successfully.")
    print("Press Q to quit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("ERROR: Could not read webcam frame.")
                break

            # Mirror camera view.
            frame = cv2.flip(frame, 1)

            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            result = tracker.detect(frame, timestamp_ms)

            # Draw hand mesh.
            frame = tracker.draw(frame, result)

            detected_hands = 0

            if result.hand_landmarks:

                for index, hand in enumerate(result.hand_landmarks):

                    features = extract_landmarks(hand)

                    if features is None:
                        continue

                    # Predict gesture.
                    prediction = model.predict(
                        np.array(features, dtype=np.float32).reshape(1, -1)
                    )[0]

                    # Get prediction confidence.
                    confidence = 0.0

                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba(
                            np.array(features, dtype=np.float32).reshape(1, -1)
                        )[0]

                        confidence = float(np.max(probabilities))

                    # Get hand side.
                    handedness = "Unknown"

                    if index < len(result.handedness):
                        handedness = (
                            result.handedness[index][0].category_name
                        )

                    # Display information.
                    x = 20
                    y = 170 + detected_hands * 110

                    cv2.putText(
                        frame,
                        f"Hand: {handedness}",
                        (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Gesture: {prediction}",
                        (x, y + 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Confidence: {confidence * 100:.1f}%",
                        (x, y + 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 200, 255),
                        2
                    )

                    detected_hands += 1

            if detected_hands == 0:
                cv2.putText(
                    frame,
                    "No hand detected",
                    (20, 170),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            cv2.imshow("Hand Gesture Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()

        print("\nWebcam stopped.")


if __name__ == "__main__":
    main()
