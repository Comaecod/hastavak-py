"""Gesture model training and persistence.

Trains a scikit-learn RandomForest classifier on collected gesture samples
and saves it locally with joblib. MediaPipe is not trained here - only our
custom classifier learns to recognise the user's gestures.
"""

import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from gesture.sample_collector import all_training_data

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "data", "models")
MODEL_FILE = os.path.join(MODELS_DIR, "gesture_model.joblib")

# Minimum number of total samples required before training is meaningful.
MIN_TOTAL_SAMPLES = 10
# Minimum number of distinct gestures required.
MIN_GESTURES = 2


class Trainer:
    """Trains and persists the gesture classifier."""

    def __init__(self):
        self.model = None
        self.trained = False

    def _ensure_dirs(self):
        os.makedirs(MODELS_DIR, exist_ok=True)

    def train(self):
        """Train a RandomForest on all collected samples.

        Returns:
            A dict with training results:
                - success (bool)
                - message (str)
                - gestures (list of str)
                - samples_per_gesture (dict str->int)
                - total_samples (int)
        """
        X_raw, y = all_training_data()

        # Validate we have enough data to train.
        if len(X_raw) == 0:
            return {
                "success": False,
                "message": "No training samples collected. Collect samples for at least two gestures first.",
                "gestures": [],
                "samples_per_gesture": {},
                "total_samples": 0,
            }

        gesture_counts = {}
        for label in y:
            gesture_counts[label] = gesture_counts.get(label, 0) + 1

        if len(gesture_counts) < MIN_GESTURES:
            return {
                "success": False,
                "message": (
                    f"Need at least {MIN_GESTURES} different gestures to train. "
                    f"Currently have {len(gesture_counts)}."
                ),
                "gestures": list(gesture_counts.keys()),
                "samples_per_gesture": gesture_counts,
                "total_samples": len(X_raw),
            }

        if len(X_raw) < MIN_TOTAL_SAMPLES:
            return {
                "success": False,
                "message": (
                    f"Need at least {MIN_TOTAL_SAMPLES} total samples to train. "
                    f"Currently have {len(X_raw)}."
                ),
                "gestures": list(gesture_counts.keys()),
                "samples_per_gesture": gesture_counts,
                "total_samples": len(X_raw),
            }

        try:
            X = np.array(X_raw, dtype=float)
            y_arr = np.array(y)

            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
            )
            self.model.fit(X, y_arr)
            self.trained = True

            self._ensure_dirs()
            joblib.dump(self.model, MODEL_FILE)

            return {
                "success": True,
                "message": "Model trained and saved successfully.",
                "gestures": list(gesture_counts.keys()),
                "samples_per_gesture": gesture_counts,
                "total_samples": len(X_raw),
            }
        except Exception as exc:  # pragma: no cover - defensive
            return {
                "success": False,
                "message": f"Training failed: {exc}",
                "gestures": list(gesture_counts.keys()),
                "samples_per_gesture": gesture_counts,
                "total_samples": len(X_raw),
            }

    def load(self):
        """Load a previously saved model from disk.

        Returns:
            True if a model was loaded, False otherwise.
        """
        if not os.path.exists(MODEL_FILE):
            self.trained = False
            self.model = None
            return False
        try:
            self.model = joblib.load(MODEL_FILE)
            self.trained = True
            return True
        except Exception:  # pragma: no cover - defensive
            self.trained = False
            self.model = None
            return False

    def is_trained(self):
        """Return True if a model is currently loaded/trained."""
        return self.trained and self.model is not None
