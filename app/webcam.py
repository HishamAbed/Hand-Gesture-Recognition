
import cv2
import time
from pathlib import Path

from src.hand_landmarks import HandTracker


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"


def main():

    if not MODEL_PATH.exists():
        print("Hand Landmarker model not found!")
        return

    print("Loading MediaPipe Hand Tracker...")

    tracker = HandTracker(str(MODEL_PATH))

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Could not open webcam.")
        tracker.close()
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    window_name = "Hand Gesture Recognition - Hand Tracking"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1100, 700)

    start_time = time.monotonic()
    frame_count = 0

    print("Hand Tracking Started!")
    print("Show your hand to the camera.")
    print("Press Q to quit.")

    try:
        while True:

            success, frame = camera.read()

            if not success:
                print("Camera frame error.")
                break

            frame = cv2.flip(frame, 1)

            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            result = tracker.detect(frame, timestamp_ms)

            frame = tracker.draw(frame, result)

            number_of_hands = (
                len(result.hand_landmarks)
                if result.hand_landmarks
                else 0
            )

            cv2.rectangle(
                frame,
                (10, 10),
                (390, 100),
                (30, 30, 30),
                -1
            )

            cv2.putText(
                frame,
                f"Hands Detected: {number_of_hands}",
                (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Press Q to exit",
                (25, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1
            )

            cv2.imshow(window_name, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()

    print("Hand Tracking Closed.")


if __name__ == "__main__":
    main()
