
import cv2
import time
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "data" / "raw"

IMAGE_SIZE = (128, 128)
CAMERA_INDEX = 0

def collect_images(class_name):
    class_dir = DATASET_DIR / class_name
    class_dir.mkdir(parents=True, exist_ok=True)

    existing_images = list(class_dir.glob("*.jpg"))
    image_count = len(existing_images)

    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        print("Error: Could not open camera.")
        return

    print(f"\nCollecting images for: {class_name}")
    print("Press SPACE to capture an image.")
    print("Press Q to finish.\n")

    last_capture_time = 0

    while True:
        ret, frame = camera.read()

        if not ret:
            print("Error: Could not read camera frame.")
            break

        frame = cv2.flip(frame, 1)
        display = frame.copy()

        cv2.putText(
            display,
            f"Class: {class_name}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            f"Images: {image_count}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            "SPACE: Capture | Q: Quit",
            (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("Hand Gesture Dataset Collection", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == 32:
            current_time = time.time()

            if current_time - last_capture_time >= 0.3:
                resized = cv2.resize(frame, IMAGE_SIZE)

                image_path = class_dir / f"{class_name}_{image_count + 1:04d}.jpg"

                cv2.imwrite(str(image_path), resized)

                image_count += 1
                last_capture_time = current_time

                print(f"Saved: {image_path.name}")

    camera.release()
    cv2.destroyAllWindows()

    print(f"\nFinished! Total images: {image_count}")


if __name__ == "__main__":
    print("HAND GESTURE DATASET COLLECTION")
    print("--------------------------------")

    class_name = input("Enter gesture class name: ").strip().lower()

    if not class_name:
        print("Error: Class name cannot be empty.")
    elif not (DATASET_DIR / class_name).is_dir():
        print("Error: This class folder does not exist.")
    else:
        collect_images(class_name)
