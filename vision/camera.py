"""Webcam access using OpenCV.

Runs the camera capture loop in a background thread so the Tkinter UI stays
responsive. Frames are made available to the UI thread through a simple
shared frame buffer guarded by a lock.
"""

import cv2
import threading


class Camera:
    """A threaded webcam reader.

    Reads frames from OpenCV's VideoCapture in a background thread. Call
    ``start()`` to begin capturing, ``read()`` to get the latest frame, and
    ``stop()`` / ``release()`` to stop and free the camera.
    """

    def __init__(self, camera_index=0):
        """Initialise the camera.

        Args:
            camera_index: Index of the webcam to open (usually 0).
        """
        self.camera_index = camera_index
        self.cap = None
        self._thread = None
        self._running = False
        self._lock = threading.Lock()
        self._frame = None
        self._error = None

    def start(self):
        """Open the webcam and start the background capture thread.

        Returns:
            True if the camera opened successfully, False otherwise.
        """
        if self._running:
            return True

        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            self._error = "Could not open webcam. Check that it is connected and not in use by another app."
            self.cap = None
            return False

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return True

    def _capture_loop(self):
        """Continuously read frames from the webcam in the background."""
        while self._running:
            ret, frame = self.cap.read()
            if not ret:
                self._error = "Failed to read a frame from the webcam."
                break
            with self._lock:
                self._frame = frame

    def read(self):
        """Return the most recently captured frame.

        Returns:
            A BGR image (NumPy array), or None if no frame is available.
        """
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self):
        """Stop the capture thread without releasing the camera."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def release(self):
        """Stop capturing and release the webcam resource."""
        self.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    @property
    def error(self):
        """Return any error message encountered while using the camera."""
        return self._error

    @property
    def is_running(self):
        """Return True if the camera capture thread is running."""
        return self._running
