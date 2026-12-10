"""HastaVak API bridge for pywebview.

Exposes Python backend methods (camera, hand detection, gesture training,
recognition) to the HTML/JavaScript frontend via window.pywebview.api.
"""

import base64
import cv2
import numpy as np

from vision.camera import Camera
from vision.hand_detector import HandDetector
from vision.landmark_processor import extract_features
from gesture.sample_collector import (
    load_gestures,
    add_gesture,
    remove_gesture,
    save_sample,
    get_sample_counts,
    load_samples,
    save_gestures,
)
from gesture.trainer import Trainer
from gesture.recognizer import Recognizer


class Api:
    """Bridge between Python backend and HTML/JS frontend."""

    def __init__(self):
        self.camera = Camera(camera_index=0)
        self.detector = HandDetector(num_hands=1)
        self.recognizer = Recognizer()
        self.trainer = Trainer()

        self._live_running = False
        self._collecting = False
        self._collect_gesture_name = ""

        # Load existing model on startup.
        self.recognizer.load()

    # ------------------------------------------------------------------ camera
    def start_camera(self):
        """Start the webcam. Returns True on success."""
        if self._collecting:
            return {"ok": False, "error": "Stop sample collection first."}
        if not self.camera.start():
            return {"ok": False, "error": self.camera.error or "Could not open webcam."}
        self._live_running = True
        return {"ok": True}

    def stop_camera(self):
        """Stop the webcam."""
        self._live_running = False
        self.camera.stop()
        return {"ok": True}

    def is_camera_running(self):
        return self._live_running

    def is_collecting(self):
        return self._collecting

    # ------------------------------------------------------------------ frame
    def get_frame(self):
        """Capture a frame, run detection/recognition, return base64 image + data.

        Returns:
            dict with keys:
                - ok (bool)
                - image (str or None): base64 JPEG data URI
                - gesture (str or None)
                - meaning (str or None)
                - confidence (float or None)
                - status (str)
        """
        if not self._live_running:
            return {"ok": False}

        frame = self.camera.read()
        if frame is None:
            return {"ok": False}

        hands_landmarks, annotated = self.detector.detect(frame)
        display_frame = annotated if annotated is not None else frame

        gesture = None
        meaning = None
        confidence = None
        status = "No hand detected."

        if hands_landmarks:
            first_hand = self.detector.get_first_hand(hands_landmarks)
            features = extract_features(first_hand)
            if features is not None:
                result = self.recognizer.predict(features)
                gesture = result["gesture"]
                meaning = result["meaning"]
                confidence = result["confidence"]
                status = result["message"]

                if gesture is None:
                    gesture = "Unknown Gesture"
                    meaning = ""
                    confidence = None
                else:
                    status = f"Recognised: {gesture}"
            else:
                status = "No hand detected."
        else:
            status = "No hand detected."

        # Encode frame as base64 JPEG.
        _, buffer = cv2.imencode(".jpg", display_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        jpg_as_text = base64.b64encode(buffer).decode("utf-8")
        image_uri = f"data:image/jpeg;base64,{jpg_as_text}"

        return {
            "ok": True,
            "image": image_uri,
            "gesture": gesture,
            "meaning": meaning,
            "confidence": confidence,
            "status": status,
        }

    # ------------------------------------------------------------------ gestures
    def get_gestures(self):
        """Return all registered gestures with sample counts."""
        gestures = load_gestures()
        counts = get_sample_counts()
        result = []
        for name, meaning in gestures.items():
            result.append({
                "name": name,
                "meaning": meaning,
                "samples": counts.get(name, 0),
            })
        return result

    def add_gesture(self, name, meaning):
        """Register a new gesture."""
        if not name:
            return {"ok": False, "error": "Please enter a gesture name."}
        if add_gesture(name, meaning):
            return {"ok": True}
        return {"ok": False, "error": f"Gesture '{name}' already exists."}

    def delete_gesture(self, name):
        """Delete a gesture and its samples."""
        remove_gesture(name)
        return {"ok": True}

    def start_collection(self, name):
        """Start collecting samples for a gesture."""
        if not name:
            return {"ok": False, "error": "Please enter a gesture name."}
        if self._live_running:
            return {"ok": False, "error": "Stop live detection first."}
        if not self.camera.start():
            return {"ok": False, "error": self.camera.error or "Could not open webcam."}
        self._collecting = True
        self._collect_gesture_name = name
        return {"ok": True}

    def stop_collection(self):
        """Stop collecting samples."""
        self._collecting = False
        self.camera.stop()
        return {"ok": True}

    def collect_sample(self):
        """Collect one sample from the current frame (called by JS loop)."""
        if not self._collecting:
            return {"ok": False}

        frame = self.camera.read()
        if frame is None:
            return {"ok": False}

        hands_landmarks, _ = self.detector.detect(frame)
        if not hands_landmarks:
            return {"ok": False, "status": "No hand detected."}

        first_hand = self.detector.get_first_hand(hands_landmarks)
        features = extract_features(first_hand)
        if features is None:
            return {"ok": False, "status": "No hand detected."}

        save_sample(self._collect_gesture_name, features)
        counts = get_sample_counts()
        return {
            "ok": True,
            "samples": counts.get(self._collect_gesture_name, 0),
            "status": f"Collecting {self._collect_gesture_name}...",
        }

    def train_model(self):
        """Train the RandomForest classifier."""
        result = self.trainer.train()
        if result["success"]:
            self.recognizer.load()
            return {
                "ok": True,
                "message": result["message"],
                "gestures": result["gestures"],
                "total_samples": result["total_samples"],
            }
        return {"ok": False, "error": result["message"]}

    def close(self):
        """Release resources."""
        self._live_running = False
        self._collecting = False
        self.camera.release()
        self.detector.close()
