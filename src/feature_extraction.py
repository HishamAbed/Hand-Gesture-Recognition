import cv2
import numpy as np

_HOG = cv2.HOGDescriptor(
    _winSize=(128, 128),
    _blockSize=(16, 16),
    _blockStride=(8, 8),
    _cellSize=(8, 8),
    _nbins=9,
)

def extract_features(gray_image):
    """Extract a HOG descriptor from a preprocessed 128x128 grayscale image."""
    if gray_image is None:
        raise ValueError("Input image is empty.")
    if len(gray_image.shape) == 3:
        gray_image = cv2.cvtColor(gray_image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray_image, (128, 128))
    return _HOG.compute(resized).flatten().astype(np.float32)
