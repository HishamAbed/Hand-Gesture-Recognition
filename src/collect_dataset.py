import re
import time
from pathlib import Path
import cv2

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "data" / "raw"
IMAGE_SIZE = (128, 128)
CAMERA_INDEX = 0

def collect_images(class_name):
    if not re.fullmatch(r"[a-z0-9_-]+", class_name):
        raise ValueError("Use only lowercase letters, numbers, hyphens, and underscores for the class name.")
    class_dir = DATASET_DIR / class_name
    class_dir.mkdir(parents=True, exist_ok=True)
    image_count = len(list(class_dir.glob("*.jpg")))
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        raise RuntimeError("Could not open camera. Check camera permissions or try another camera index.")
    print(f"Collecting images for: {class_name}")
    print("Press SPACE to capture an image; press Q to finish.")
    last_capture_time = 0
    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                print("Could not read camera frame.")
                break
            frame = cv2.flip(frame, 1)
            display = frame.copy()
            cv2.putText(display, f"Class: {class_name} | Images: {image_count}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display, "SPACE: Capture | Q: Quit", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Hand Gesture Dataset Collection", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == 32 and time.time() - last_capture_time >= 0.3:
                resized = cv2.resize(frame, IMAGE_SIZE)
                image_path = class_dir / f"{class_name}_{image_count + 1:04d}.jpg"
                if cv2.imwrite(str(image_path), resized):
                    image_count += 1
                    last_capture_time = time.time()
                    print(f"Saved: {image_path.name}")
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"Finished. Total images for {class_name}: {image_count}")

if __name__ == "__main__":
    name = input("Enter a gesture class name (e.g. open_palm): ").strip().lower()
    try:
        collect_images(name)
    except (ValueError, RuntimeError) as error:
        print(f"Error: {error}")
