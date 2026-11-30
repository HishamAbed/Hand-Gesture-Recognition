
import cv2
import numpy as np


IMAGE_SIZE = (128, 128)


def preprocess_image(image_path):
    """
    Load and preprocess a hand gesture image.

    Steps:
    1. Read image
    2. Convert to grayscale
    3. Resize image
    4. Apply Gaussian blur
    5. Apply histogram equalization

    Returns:
        Preprocessed grayscale image.
    """

    # Read image
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Convert BGR to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Resize image
    resized = cv2.resize(gray, IMAGE_SIZE)

    # Reduce noise
    blurred = cv2.GaussianBlur(resized, (3, 3), 0)

    # Improve contrast
    equalized = cv2.equalizeHist(blurred)

    return equalized


def preprocess_array(image):
    """
    Preprocess an image already loaded into memory.
    """

    if image is None:
        raise ValueError("Input image is empty.")

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    resized = cv2.resize(gray, IMAGE_SIZE)
    blurred = cv2.GaussianBlur(resized, (3, 3), 0)
    equalized = cv2.equalizeHist(blurred)

    return equalized

