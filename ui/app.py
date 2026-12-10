"""HastaVak Tkinter desktop application.

Two tabs:
    1. Live Detection  - webcam feed, landmark overlay, gesture recognition.
    2. Train Gestures  - collect samples, save gestures, train the model.

Layout:
    - Header: school logo on the left, title centered.
    - Live tab: camera feed on the left, detected text + buttons on the right.
    - Train tab: camera preview on the left (same size), form controls on the right.
    - Footer: "Venkata Vishnu" centered in grey.

The camera runs on a background thread so the UI stays responsive. All
Tkinter updates happen on the main thread via root.after polling.
"""

import tkinter as tk
from tkinter import ttk, messagebox

import cv2
from PIL import Image, ImageTk

from vision.camera import Camera
from vision.hand_detector import HandDetector
from vision.landmark_processor import extract_features
from gesture.sample_collector import (
    load_gestures,
    add_gesture,
    save_sample,
    get_sample_counts,
    clear_samples,
)
from gesture.trainer import Trainer
from gesture.recognizer import Recognizer


# Display size for the webcam feed.
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480

# Polling interval (ms) for the UI update loop (~30 FPS).
UI_POLL_MS = 30

# Path to the school logo (user drops their logo here).
SCHOOL_LOGO_PATH = "assets/school_logo.png"


class HastaVakApp:
    """Main application window."""

    def __init__(self, root):
        self.root = root
        self.root.title("HastaVak (हस्तवाक्) - Hand Gesture Recognition")
        self.root.geometry("1000x700")
        self.root.minsize(900, 650)

        # Core components.
        self.camera = Camera(camera_index=0)
        self.detector = HandDetector(num_hands=1)
        self.recognizer = Recognizer()
        self.trainer = Trainer()

        # State.
        self._live_running = False
        self._collecting = False
        self._collect_gesture_name = ""
        self._photo = None  # keep a reference to the current PhotoImage

        self._build_ui()
        self._load_existing_model()
        self._refresh_gesture_list()

        # Start the UI polling loop.
        self._poll()

        # Release camera when the window closes.
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        # --- Header: logo on left, title centered ---
        header = ttk.Frame(self.root, padding=15)
        header.pack(fill=tk.X)

        header_row = ttk.Frame(header)
        header_row.pack(fill=tk.X, pady=(0, 10))

        # School logo placeholder on the left.
        self.logo_label = tk.Label(header_row, bg="#222222", width=12, height=5)
        self.logo_label.pack(side=tk.LEFT, padx=(0, 20))
        self._load_logo_placeholder()

        # Centered title block.
        title_frame = ttk.Frame(header_row)
        title_frame.pack(side=tk.LEFT, expand=True, anchor=tk.CENTER)

        ttk.Label(
            title_frame,
            text="HastaVak (हस्तवाक्)",
            font=("Segoe UI", 26, "bold"),
            anchor=tk.CENTER,
        ).pack()
        ttk.Label(
            title_frame,
            text="Turning Gestures into Words.",
            font=("Segoe UI", 14, "italic"),
            foreground="#555555",
            anchor=tk.CENTER,
        ).pack(pady=(4, 0))
        ttk.Label(
            title_frame,
            text="ABHA Science Fair 2026",
            font=("Segoe UI", 12),
            foreground="#555555",
            anchor=tk.CENTER,
        ).pack(pady=(6, 0))
        ttk.Label(
            title_frame,
            text="Sri Kanchi Kamakoti Sankara Vidyalaya",
            font=("Segoe UI", 12),
            foreground="#555555",
            anchor=tk.CENTER,
        ).pack()

        # --- Tabs ---
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

        self._build_live_tab()
        self._build_train_tab()

        # --- Footer: just "Venkata Vishnu" centered in grey ---
        footer = ttk.Frame(self.root, padding=10)
        footer.pack(fill=tk.X, side=tk.BOTTOM)
        ttk.Label(
            footer,
            text="Venkata Vishnu",
            font=("Segoe UI", 11),
            foreground="#666666",
            anchor=tk.CENTER,
        ).pack()

        # --- Status bar ---
        self.status_var = tk.StringVar(value="Ready")
        status = ttk.Label(
            self.root,
            textvariable=self.status_var,
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding=6,
        )
        status.pack(fill=tk.X, side=tk.BOTTOM)

    def _load_logo_placeholder(self):
        """Load school logo if present, otherwise show placeholder text."""
        try:
            img = Image.open(SCHOOL_LOGO_PATH)
            img = img.resize((100, 100), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image=img)
            self.logo_label.configure(image=photo, text="")
            self.logo_label.image = photo  # keep reference
        except Exception:
            # Placeholder: show a simple box with text.
            self.logo_label.configure(
                text="SCHOOL\nLOGO",
                fg="#ffffff",
                bg="#222222",
                font=("Segoe UI", 10, "bold"),
                anchor=tk.CENTER,
            )

    # ==================================================================
    # LIVE DETECTION TAB
    # ==================================================================
    def _build_live_tab(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="Live Detection")

        # Split: camera on left, info + buttons on right.
        split = ttk.Frame(tab)
        split.pack(fill=tk.BOTH, expand=True)

        # Left: camera feed (placeholder when off).
        self.live_video = tk.Label(split, bg="#222222", relief=tk.SUNKEN)
        self.live_video.pack(side=tk.LEFT, padx=(0, 15), expand=True, fill=tk.BOTH)
        self._show_live_placeholder()

        # Right: detected text + buttons.
        right = ttk.Frame(split, padding=10)
        right.pack(side=tk.RIGHT, fill=tk.Y)

        # Detected gesture info (on the left of the right panel).
        info_frame = ttk.Frame(right)
        info_frame.pack(fill=tk.Y, pady=(0, 20))

        ttk.Label(
            info_frame,
            text="Detected Hand Gesture:",
            font=("Segoe UI", 11, "bold"),
            foreground="#555555",
            anchor=tk.W,
        ).pack(anchor=tk.W, pady=(0, 4))

        self.live_gesture_var = tk.StringVar(value="Recognized text will show up here")
        self.live_gesture = ttk.Label(
            info_frame,
            textvariable=self.live_gesture_var,
            font=("Segoe UI", 18, "bold"),
            anchor=tk.W,
        )
        self.live_gesture.pack(anchor=tk.W, pady=(0, 6))

        self.live_meaning_var = tk.StringVar(value="")
        self.live_meaning = ttk.Label(
            info_frame,
            textvariable=self.live_meaning_var,
            font=("Segoe UI", 13),
            foreground="#333333",
            anchor=tk.W,
        )
        self.live_meaning.pack(anchor=tk.W, pady=(0, 6))

        self.live_conf_var = tk.StringVar(value="")
        self.live_conf = ttk.Label(
            info_frame,
            textvariable=self.live_conf_var,
            font=("Segoe UI", 11),
            foreground="#666666",
            anchor=tk.W,
        )
        self.live_conf.pack(anchor=tk.W)

        # Buttons on the right side.
        btn_frame = ttk.Frame(right)
        btn_frame.pack(fill=tk.Y)
        self.btn_live_start = ttk.Button(
            btn_frame, text="Start Camera", command=self._start_live
        )
        self.btn_live_start.pack(pady=(0, 8))
        self.btn_live_stop = ttk.Button(
            btn_frame, text="Stop Camera", command=self._stop_live, state=tk.DISABLED
        )
        self.btn_live_stop.pack()

    def _show_live_placeholder(self):
        """Show a placeholder message on the video feed when camera is off."""
        self.live_video.configure(
            text="Camera not started\nClick 'Start Camera' to begin",
            fg="#ffffff",
            bg="#222222",
            font=("Segoe UI", 12),
            anchor=tk.CENTER,
            image="",
        )
        self.live_video.image = None

    # ==================================================================
    # TRAIN GESTURES TAB
    # ==================================================================
    def _build_train_tab(self):
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="Train Gestures")

        # Split: camera preview on left (same size as live), controls on right.
        split = ttk.Frame(tab)
        split.pack(fill=tk.BOTH, expand=True)

        # Left: camera preview placeholder (same size as live tab).
        self.train_video = tk.Label(split, bg="#222222", relief=tk.SUNKEN)
        self.train_video.pack(side=tk.LEFT, padx=(0, 15), expand=True, fill=tk.BOTH)
        self._show_train_placeholder()

        # Right: all controls.
        right = ttk.Frame(split, padding=10)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Inputs.
        form = ttk.Frame(right)
        form.pack(fill=tk.X, pady=(0, 15))

        ttk.Label(form, text="Gesture name:").grid(row=0, column=0, sticky=tk.W)
        self.train_name_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.train_name_var, width=30).grid(
            row=0, column=1, sticky=tk.W, padx=6
        )

        ttk.Label(form, text="Meaning:").grid(row=1, column=0, sticky=tk.W, pady=(6, 0))
        self.train_meaning_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.train_meaning_var, width=30).grid(
            row=1, column=1, sticky=tk.W, padx=6, pady=(6, 0)
        )

        self.btn_save_gesture = ttk.Button(
            form, text="Save Gesture", command=self._save_gesture
        )
        self.btn_save_gesture.grid(row=2, column=0, columnspan=2, pady=(12, 0))

        # Collection controls.
        coll = ttk.Frame(right)
        coll.pack(fill=tk.X, pady=(0, 10))
        self.btn_collect_start = ttk.Button(
            coll, text="Start Collection", command=self._start_collection
        )
        self.btn_collect_start.pack(side=tk.LEFT, padx=5)
        self.btn_collect_stop = ttk.Button(
            coll, text="Stop Collection", command=self._stop_collection, state=tk.DISABLED
        )
        self.btn_collect_stop.pack(side=tk.LEFT, padx=5)

        # Sample count.
        self.train_count_var = tk.StringVar(value="Samples: 0")
        ttk.Label(right, textvariable=self.train_count_var, font=("Segoe UI", 11)).pack(
            pady=(0, 15), anchor=tk.W
        )

        # Train model.
        self.btn_train = ttk.Button(
            right, text="Train Model", command=self._train_model
        )
        self.btn_train.pack(anchor=tk.W, pady=(0, 15))

        # Existing gestures list.
        ttk.Label(
            right, text="Registered gestures:", font=("Segoe UI", 10, "bold")
        ).pack(anchor=tk.W, pady=(0, 4))
        self.gesture_listbox = tk.Listbox(right, height=6, width=40)
        self.gesture_listbox.pack(fill=tk.BOTH, expand=True)

    def _show_train_placeholder(self):
        """Show a placeholder message on the train video preview."""
        self.train_video.configure(
            text="Camera not started\nClick 'Start Collection' to begin",
            fg="#ffffff",
            bg="#222222",
            font=("Segoe UI", 12),
            anchor=tk.CENTER,
            image="",
        )
        self.train_video.image = None

    # ------------------------------------------------------------------ helpers
    def _load_existing_model(self):
        """Load the trained model if one exists."""
        if self.recognizer.load():
            self.status_var.set("Trained model loaded.")
        else:
            self.status_var.set("No trained model yet. Train some gestures.")

    def _refresh_gesture_list(self):
        """Refresh the list of registered gestures in the train tab."""
        self.gesture_listbox.delete(0, tk.END)
        gestures = load_gestures()
        for name, meaning in gestures.items():
            self.gesture_listbox.insert(tk.END, f"{name} - {meaning}")

    def _resize_frame(self, frame):
        """Resize an OpenCV frame to fit the display area."""
        h, w = frame.shape[:2]
        scale = min(DISPLAY_WIDTH / w, DISPLAY_HEIGHT / h)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def _frame_to_photo(self, frame):
        """Convert a BGR frame to an ImageTk.PhotoImage."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        return ImageTk.PhotoImage(image=img)

    def _show_frame(self, label, frame):
        """Display a frame on a Tkinter label, keeping the image reference."""
        photo = self._frame_to_photo(frame)
        label.configure(image=photo)
        label.image = photo  # prevent garbage collection

    # ---------------------------------------------------------------- live tab
    def _start_live(self):
        if self._collecting:
            messagebox.showwarning(
                "Busy", "Stop sample collection before starting live detection."
            )
            return
        if not self.camera.start():
            messagebox.showerror("Camera error", self.camera.error or "Could not open webcam.")
            return
        if not self.recognizer.is_trained():
            messagebox.showwarning(
                "No model",
                "No trained model found. Please train gestures first in the Train Gestures tab.",
            )
        self._live_running = True
        self.btn_live_start.configure(state=tk.DISABLED)
        self.btn_live_stop.configure(state=tk.NORMAL)
        self.status_var.set("Live detection running.")

    def _stop_live(self):
        self._live_running = False
        self.camera.stop()
        self.btn_live_start.configure(state=tk.NORMAL)
        self.btn_live_stop.configure(state=tk.DISABLED)
        self._show_live_placeholder()
        self.live_gesture_var.set("Recognized text will show up here")
        self.live_meaning_var.set("")
        self.live_conf_var.set("")
        self.status_var.set("Camera stopped.")

    # ------------------------------------------------------------- train tab
    def _save_gesture(self):
        name = self.train_name_var.get().strip()
        meaning = self.train_meaning_var.get().strip()
        if not name:
            messagebox.showerror("Invalid input", "Please enter a gesture name.")
            return
        if add_gesture(name, meaning):
            self.train_name_var.set("")
            self.train_meaning_var.set("")
            self._refresh_gesture_list()
            self.status_var.set(f"Gesture '{name}' saved.")
        else:
            messagebox.showerror("Duplicate", f"Gesture '{name}' already exists.")

    def _start_collection(self):
        name = self.train_name_var.get().strip()
        if not name:
            messagebox.showerror("Invalid input", "Please enter a gesture name before collecting.")
            return
        if self._live_running:
            messagebox.showwarning(
                "Busy", "Stop live detection before starting sample collection."
            )
            return
        if not self.camera.start():
            messagebox.showerror("Camera error", self.camera.error or "Could not open webcam.")
            return
        self._collecting = True
        self._collect_gesture_name = name
        self.btn_collect_start.configure(state=tk.DISABLED)
        self.btn_collect_stop.configure(state=tk.NORMAL)
        self.status_var.set(f"Collecting samples for '{name}'...")

    def _stop_collection(self):
        self._collecting = False
        self.camera.stop()
        self.btn_collect_start.configure(state=tk.NORMAL)
        self.btn_collect_stop.configure(state=tk.DISABLED)
        self._show_train_placeholder()
        self._update_sample_count()
        self.status_var.set("Collection stopped.")

    def _update_sample_count(self):
        counts = get_sample_counts()
        total = sum(counts.values())
        self.train_count_var.set(f"Samples: {total}")

    def _train_model(self):
        result = self.trainer.train()
        if result["success"]:
            self.recognizer.load()
            self._refresh_gesture_list()
            self.status_var.set(result["message"])
            messagebox.showinfo(
                "Training complete",
                (
                    f"Model trained and saved.\n"
                    f"Gestures: {', '.join(result['gestures'])}\n"
                    f"Total samples: {result['total_samples']}"
                ),
            )
        else:
            self.status_var.set(result["message"])
            messagebox.showerror("Training failed", result["message"])

    # ------------------------------------------------------------------ poll
    def _poll(self):
        """Repeatedly read the latest frame and update the UI."""
        frame = self.camera.read()

        if frame is not None and (self._live_running or self._collecting):
            landmarks, annotated = self.detector.detect(frame)

            if self._live_running:
                self._show_frame(self.live_video, annotated if annotated is not None else frame)
                self._process_live(landmarks)
            elif self._collecting:
                self._show_frame(self.train_video, annotated if annotated is not None else frame)
                self._process_collection(landmarks)

        self.root.after(UI_POLL_MS, self._poll)

    def _process_live(self, landmarks):
        """Run recognition on detected landmarks and update live labels."""
        if landmarks is None:
            self.live_gesture_var.set("Recognized text will show up here")
            self.live_meaning_var.set("")
            self.live_conf_var.set("")
            self.status_var.set("No hand detected.")
            return

        features = extract_features(landmarks)
        result = self.recognizer.predict(features)

        gesture = result["gesture"]
        meaning = result["meaning"]
        confidence = result["confidence"]
        message = result["message"]

        if gesture is None:
            self.live_gesture_var.set("Unknown Gesture")
            self.live_meaning_var.set("")
            self.live_conf_var.set("")
            self.status_var.set(message)
        else:
            self.live_gesture_var.set(gesture)
            self.live_meaning_var.set(meaning if meaning else "")
            if confidence is not None:
                self.live_conf_var.set(f"Confidence: {confidence:.0%}")
            self.status_var.set(f"Recognised: {gesture}")

    def _process_collection(self, landmarks):
        """Save a sample from detected landmarks during collection."""
        if landmarks is None:
            return
        features = extract_features(landmarks)
        if features is not None:
            save_sample(self._collect_gesture_name, features)
            self._update_sample_count()

    # ------------------------------------------------------------------ close
    def _on_close(self):
        self._stop_live()
        self._stop_collection()
        self.detector.close()
        self.camera.release()
        self.root.destroy()
