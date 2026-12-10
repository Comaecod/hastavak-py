"""Hand detection using MediaPipe Tasks API.

Wraps MediaPipe's pretrained HandLandmarker to detect hands in a webcam
frame and expose the 21 hand landmarks. MediaPipe itself is pretrained and
is never trained by this application - it is only used to extract landmarks.

This uses the MediaPipe ``tasks`` API (available in modern mediapipe wheels),
which requires a bundled TensorFlow Lite model asset
(``vision/hand_landmarker.task``).
"""

import os

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

# MediaPipe hand connections (landmark index pairs) for drawing the skeleton.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (5, 6), (6, 7), (7, 8),                # index finger
    (9, 10), (10, 11), (11, 12),           # middle finger
    (13, 14), (14, 15), (15, 16),          # ring finger
    (17, 18), (18, 19), (19, 20),          # pinky finger
    (0, 5), (5, 9), (9, 13), (13, 17), (17, 0),  # palm
]

LANDMARK_COLOR = (0, 255, 0)   # green
CONNECTION_COLOR = (255, 0, 0)  # blue
RADIUS = 3
THICKNESS = 2


class HandDetector:
    """Detects hands and extracts 21 landmarks per hand using MediaPipe Tasks."""

    def __init__(self,
                 num_hands=1,
                 min_detection_confidence=0.5,
                 min_presence_confidence=0.5,
                 min_tracking_confidence=0.5):
        """Initialise the MediaPipe HandLandmarker.

        Args:
            num_hands: Maximum number of hands to detect.
            min_detection_confidence: Minimum confidence for detection.
            min_presence_confidence: Minimum confidence for hand presence.
            min_tracking_confidence: Minimum confidence for tracking.
        """
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"MediaPipe hand landmarker model not found at {MODEL_PATH}"
            )

        base_options = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def detect(self, frame):
        """Detect hand landmarks in a BGR image frame.

        Args:
            frame: A BGR image (NumPy array) from OpenCV.

        Returns:
            A tuple (landmarks, annotated_frame) where:
                - landmarks: A list of 21 landmark-like objects (each with
                  ``x`` and ``y`` attributes in [0, 1]) for the first detected
                  hand, or None if no hand is found.
                - annotated_frame: The input frame with hand landmarks drawn
                  on it (useful for preview/display).
        """
        if frame is None:
            return None, None

        # MediaPipe Tasks expects an SRGB image.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_image)

        annotated_frame = frame.copy()
        landmarks = None

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]  # list of 21 landmarks
            self._draw_landmarks(annotated_frame, landmarks)

        return landmarks, annotated_frame

    def _draw_landmarks(self, frame, landmarks):
        """Draw the 21 landmarks and connections onto the frame."""
        h, w = frame.shape[:2]
        points = []
        for lm in landmarks:
            points.append((int(lm.x * w), int(lm.y * h)))

        # Draw connections.
        for (i, j) in HAND_CONNECTIONS:
            if i < len(points) and j < len(points):
                cv2.line(frame, points[i], points[j], CONNECTION_COLOR, THICKNESS)

        # Draw landmark points.
        for (x, y) in points:
            cv2.circle(frame, (x, y), RADIUS, LANDMARK_COLOR, -1)

    def close(self):
        """Release MediaPipe resources."""
        try:
            self.detector.close()
        except Exception:
            pass
