"""Live gesture recognition.

Loads the trained classifier and predicts a gesture from a normalised
landmark feature vector, returning the gesture name, confidence, and meaning.
"""

import os

import joblib
import numpy as np

from gesture.sample_collector import load_gestures

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_FILE = os.path.join(BASE_DIR, "data", "models", "gesture_model.joblib")

# Confidence threshold below which a prediction is treated as unknown.
CONFIDENCE_THRESHOLD = 0.60


class Recognizer:
    """Recognises gestures using the trained custom classifier."""

    def __init__(self):
        self.model = None
        self.trained = False
        self.gestures = {}

    def load(self):
        """Load the trained model and gesture meanings from disk.

        Returns:
            True if the model and meanings were loaded, False otherwise.
        """
        self.gestures = load_gestures()
        if not os.path.exists(MODEL_FILE):
            self.trained = False
            self.model = None
            return False
        try:
            self.model = joblib.load(MODEL_FILE)
            self.trained = True
            return True
        except Exception:
            self.trained = False
            self.model = None
            return False

    def is_trained(self):
        """Return True if a model is loaded and ready."""
        return self.trained and self.model is not None

    def predict(self, feature_vector):
        """Predict the gesture for a normalised feature vector.

        Args:
            feature_vector: A list of normalised floats (e.g. 42 values).

        Returns:
            A dict with:
                - gesture (str or None): predicted gesture name, or None if
                  no hand / unknown / not trained.
                - meaning (str or None): the gesture's meaning, or None.
                - confidence (float or None): prediction confidence 0-1.
                - message (str): a human-readable status message.
        """
        if not self.is_trained():
            return {
                "gesture": None,
                "meaning": None,
                "confidence": None,
                "message": "No trained model. Train gestures first.",
            }

        if feature_vector is None:
            return {
                "gesture": None,
                "meaning": None,
                "confidence": None,
                "message": "No hand detected.",
            }

        try:
            X = np.array([feature_vector], dtype=float)
            probs = self.model.predict_proba(X)[0]
            best_idx = int(np.argmax(probs))
            confidence = float(probs[best_idx])
            gesture = str(self.model.classes_[best_idx])
        except Exception:
            return {
                "gesture": None,
                "meaning": None,
                "confidence": None,
                "message": "Prediction failed.",
            }

        if confidence < CONFIDENCE_THRESHOLD:
            return {
                "gesture": None,
                "meaning": None,
                "confidence": confidence,
                "message": "Unknown Gesture",
            }

        meaning = self.gestures.get(gesture, "")
        return {
            "gesture": gesture,
            "meaning": meaning,
            "confidence": confidence,
            "message": gesture,
        }
