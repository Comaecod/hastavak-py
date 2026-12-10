"""Hand landmark processing for HastaVak.

Converts MediaPipe hand landmarks (21 points) into a normalised numerical
feature vector suitable for training and classifying gestures.

The normalisation makes the features invariant to hand position and scale
in the camera frame:
    1. Translate so the wrist (landmark 0) is the origin.
    2. Scale by the distance from wrist to the middle-finger tip (landmark 12).
    3. Flatten the (x, y) pairs into a single 1D vector.
"""

import math

import numpy as np

# MediaPipe hand landmark indices used for normalisation.
WRIST = 0
MIDDLE_FINGER_TIP = 12
NUM_LANDMARKS = 21

# Small constant to avoid division by zero when the hand is not visible.
EPSILON = 1e-6


def landmarks_to_list(landmarks):
    """Convert MediaPipe landmark objects into a list of (x, y) tuples.

    Args:
        landmarks: A MediaPipe NormalizedLandmarkList (or similar) with a
            ``landmark`` attribute containing 21 landmarks, each exposing
            ``x`` and ``y`` attributes in the range [0, 1].

    Returns:
        A list of 21 (x, y) tuples, or None if the input is invalid.
    """
    if landmarks is None:
        return None
    # Accept either a plain list of landmarks (Tasks API) or a solutions-style
    # container exposing a ``landmark`` attribute.
    pts = getattr(landmarks, "landmark", landmarks)
    try:
        points = [(lm.x, lm.y) for lm in pts]
    except (AttributeError, TypeError):
        return None
    if len(points) != NUM_LANDMARKS:
        return None
    return points


def normalise_landmarks(points):
    """Normalise landmark points for translation- and scale-invariance.

    The wrist is moved to the origin and all points are scaled by the
    wrist-to-middle-finger-tip distance.

    Args:
        points: A list of 21 (x, y) tuples.

    Returns:
        A flat list of 42 floats (x0, y0, x1, y1, ...) representing the
        normalised landmarks, or None if normalisation fails.
    """
    if points is None or len(points) != NUM_LANDMARKS:
        return None

    wrist_x, wrist_y = points[WRIST]

    # Translate so the wrist is at the origin.
    translated = [(x - wrist_x, y - wrist_y) for (x, y) in points]

    # Scale by the distance from wrist to middle-finger tip.
    tip_x, tip_y = translated[MIDDLE_FINGER_TIP]
    scale = math.hypot(tip_x, tip_y)
    if scale < EPSILON:
        scale = EPSILON

    scaled = [(x / scale, y / scale) for (x, y) in translated]

    # Flatten into a 1D feature vector.
    feature_vector = []
    for (x, y) in scaled:
        feature_vector.append(float(x))
        feature_vector.append(float(y))
    return feature_vector


def extract_features(landmarks):
    """Extract a normalised feature vector from MediaPipe landmarks.

    This is the main entry point: convert landmarks to (x, y) points, then
    normalise them into a flat feature vector.

    Args:
        landmarks: MediaPipe hand landmarks object.

    Returns:
        A list of 42 floats, or None if the landmarks are invalid.
    """
    points = landmarks_to_list(landmarks)
    if points is None:
        return None
    return normalise_landmarks(points)


def features_to_array(feature_vector):
    """Convert a feature vector list into a NumPy array.

    Args:
        feature_vector: A list of floats.

    Returns:
        A 1D NumPy array of floats, or None if the input is invalid.
    """
    if feature_vector is None:
        return None
    return np.array(feature_vector, dtype=float)
