
import argparse
import csv
import os
import time

import cv2

from src.hand_landmarks import HandTracker


GESTURES = [
    "open_palm",
    "fist",
    "one",
    "two",
    "three",
    "four",
    "five",
    "thumbs_up",
    "thumbs_down",
    "ok",
    "peace",
    "rock",
    "call_me",
    "stop",
    "point_left",
]

MODEL_PATH = "models/hand_landmarker.task"
OUTPUT_DIR = "data/real"
CSV_PATH = os.path.join(OUTPUT_DIR, "gesture_landmarks.csv")


def extract_landmarks(hand_landmarks):
    """Convert 21 hand landmarks into 63 normalized coordinates."""

    wrist = hand_landmarks[0]

    # Use the distance from wrist to middle-finger MCP for scale normalization.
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
    parser = argparse.ArgumentParser(
        description="Collect real hand gesture landmark data."
    )
    parser.add_argument(
        "--gesture",
        required=True,
        choices=GESTURES,
        help="Gesture label to collect."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=150,
        help="Number of samples to collect."
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    file_exists = os.path.isfile(CSV_PATH)

    with open(CSV_PATH, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)

        if not file_exists or os.path.getsize(CSV_PATH) == 0:
            header = ["gesture", "handedness"]
            header += [
                f"{axis}{i}"
                for i in range(21)
                for axis in ("x", "y", "z")
            ]
            writer.writerow(header)

        tracker = HandTracker(MODEL_PATH)
        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            print("ERROR: Could not open webcam.")
            tracker.close()
            return

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        collected = 0
        last_capture = 0.0
        capture_interval = 0.20
        start_time = time.monotonic()

        print(f"\nCollecting gesture: {args.gesture}")
        print(f"Target samples: {args.samples}")
        print("Show your hand to the camera.")
        print("Press Q to stop.\n")

        try:
            while collected < args.samples:
                success, frame = camera.read()

                if not success:
                    print("ERROR: Could not read from webcam.")
                    break

                # Mirror the camera view for a natural experience.
                frame = cv2.flip(frame, 1)

                timestamp_ms = int(
                    (time.monotonic() - start_time) * 1000
                )

                result = tracker.detect(frame, timestamp_ms)
                frame = tracker.draw(frame, result)

                current_time = time.monotonic()

                if result.hand_landmarks:
                    if current_time - last_capture >= capture_interval:
                        for index, hand in enumerate(result.hand_landmarks):
                            features = extract_landmarks(hand)

                            if features is None:
                                continue

                            handedness = "Unknown"

                            if index < len(result.handedness):
                                handedness = (
                                    result.handedness[index][0].category_name
                                )

                            writer.writerow([
                                args.gesture,
                                handedness,
                                *features
                            ])

                            collected += 1
                            last_capture = current_time

                            if collected >= args.samples:
                                break

                cv2.putText(
                    frame,
                    f"Gesture: {args.gesture}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Samples: {collected}/{args.samples}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "Press Q to quit",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                cv2.imshow("Hand Gesture Data Collection", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:
            camera.release()
            tracker.close()
            cv2.destroyAllWindows()
            csv_file.flush()

        print("\nCollection finished.")
        print(f"Samples collected: {collected}")
        print(f"Saved to: {CSV_PATH}")


if __name__ == "__main__":
    main()
