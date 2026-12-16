import cv2
import numpy as np

from src.config import IMAGE_SIZE


def preprocess_image(image):
    """Convert image to grayscale, resize and normalize contrast."""
    if image is None:
        raise ValueError("Could not read image")

    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = cv2.resize(image, IMAGE_SIZE)
    image = cv2.GaussianBlur(image, (3, 3), 0)
    image = cv2.equalizeHist(image)

    return image


def extract_hog(image):
    """Extract Histogram of Oriented Gradients features."""
    hog = cv2.HOGDescriptor(
        _winSize=(128, 128),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )

    features = hog.compute(image)
    return features.flatten()


def extract_hu_moments(image):
    """Extract seven Hu Moments with logarithmic scaling."""
    moments = cv2.moments(image)
    hu = cv2.HuMoments(moments).flatten()

    # Log transform keeps very small Hu values numerically manageable.
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)

    return hu


def extract_features(image):
    """Combine HOG and Hu Moments into one feature vector."""
    processed = preprocess_image(image)

    hog_features = extract_hog(processed)
    hu_features = extract_hu_moments(processed)

    return np.concatenate([hog_features, hu_features]).astype(np.float32)