"""Gesture sample collection and storage.

Collects normalised landmark feature vectors labelled with gesture names and
persists them locally so they survive application restarts.

Data layout:
    data/gestures.json    - mapping of gesture name -> meaning
    data/samples/<name>.json - list of feature vectors for a gesture
"""

import json
import os

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
SAMPLES_DIR = os.path.join(DATA_DIR, "samples")
GESTURES_FILE = os.path.join(DATA_DIR, "gestures.json")


def _ensure_dirs():
    """Ensure the data directories exist."""
    os.makedirs(SAMPLES_DIR, exist_ok=True)


def load_gestures():
    """Load the gesture name -> meaning mapping from gestures.json.

    Returns:
        A dict mapping gesture name (str) to meaning (str).
    """
    _ensure_dirs()
    if not os.path.exists(GESTURES_FILE):
        return {}
    try:
        with open(GESTURES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return {}


def save_gestures(gestures):
    """Persist the gesture name -> meaning mapping to gestures.json.

    Args:
        gestures: A dict mapping gesture name (str) to meaning (str).
    """
    _ensure_dirs()
    with open(GESTURES_FILE, "w", encoding="utf-8") as f:
        json.dump(gestures, f, indent=2, ensure_ascii=False)


def add_gesture(name, meaning):
    """Register a new gesture name and its meaning.

    Args:
        name: The gesture name.
        meaning: What the gesture should display as its meaning.

    Returns:
        True if the gesture was added, False if the name already exists.
    """
    gestures = load_gestures()
    if name in gestures:
        return False
    gestures[name] = meaning
    save_gestures(gestures)
    return True


def remove_gesture(name):
    """Remove a gesture and all of its collected samples.

    Args:
        name: The gesture name to remove.

    Returns:
        True if removed, False if the gesture did not exist.
    """
    gestures = load_gestures()
    if name not in gestures:
        return False
    del gestures[name]
    save_gestures(gestures)
    sample_path = os.path.join(SAMPLES_DIR, f"{name}.json")
    if os.path.exists(sample_path):
        os.remove(sample_path)
    return True


def _samples_path(gesture_name):
    """Return the file path for a gesture's samples."""
    return os.path.join(SAMPLES_DIR, f"{gesture_name}.json")


def save_sample(gesture_name, feature_vector):
    """Append a single normalised feature vector to a gesture's samples.

    Args:
        gesture_name: The label for this sample.
        feature_vector: A list of normalised floats (e.g. 42 values).

    Returns:
        True if saved successfully.
    """
    _ensure_dirs()
    path = _samples_path(gesture_name)
    samples = []
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                samples = json.load(f)
            if not isinstance(samples, list):
                samples = []
        except (json.JSONDecodeError, OSError):
            samples = []
    samples.append([float(v) for v in feature_vector])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(samples, f)
    return True


def load_samples(gesture_name):
    """Load all collected feature vectors for a gesture.

    Args:
        gesture_name: The gesture label.

    Returns:
        A list of feature vectors (each a list of floats), or an empty list.
    """
    path = _samples_path(gesture_name)
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            samples = json.load(f)
        if isinstance(samples, list):
            return samples
    except (json.JSONDecodeError, OSError):
        pass
    return []


def get_sample_counts():
    """Return the number of collected samples per gesture.

    Returns:
        A dict mapping gesture name (str) to sample count (int).
    """
    gestures = load_gestures()
    counts = {}
    for name in gestures:
        counts[name] = len(load_samples(name))
    return counts


def clear_samples(gesture_name):
    """Delete all collected samples for a gesture.

    Args:
        gesture_name: The gesture label.

    Returns:
        True if samples were cleared (or none existed), False on error.
    """
    path = _samples_path(gesture_name)
    if os.path.exists(path):
        try:
            os.remove(path)
            return True
        except OSError:
            return False
    return True


def all_training_data():
    """Gather all samples and labels across every registered gesture.

    Returns:
        A tuple (X, y) where X is a list of feature vectors and y is the
        matching list of gesture labels. Returns ([], []) if no data.
    """
    gestures = load_gestures()
    X = []
    y = []
    for name in gestures:
        for vector in load_samples(name):
            X.append(vector)
            y.append(name)
    return X, y
