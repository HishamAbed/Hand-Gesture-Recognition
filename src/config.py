from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "data" / "synthetic"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

IMAGE_SIZE = (128, 128)
RANDOM_STATE = 42

GESTURES = [
    "open_palm", "fist", "one", "two", "three",
    "four", "five", "thumbs_up", "thumbs_down", "ok",
    "peace", "rock", "call_me", "stop", "point_left",
]

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
