# HastaVak (हस्तवाक्)

Turning Gestures into Words.

A lightweight desktop application for hand gesture recognition,
built for the ABHA Science Fair 2026 at Sri Kanchi Kamakoti Sankara
Vidyalaya.

This version uses **Python + pywebview** with an HTML/CSS/JS frontend
for a modern UI/UX, and OpenCV + MediaPipe + scikit-learn on the backend.

## Features

1. **Live Detection** – Detect hand gestures through your webcam and see
   their assigned meaning and prediction confidence. Camera feed on the
   left, detected text and controls on the right.
2. **Train Gestures** – Teach the app new gestures using a clean interface.
   Collect webcam samples and train a local classifier.

## How it works

Webcam → OpenCV → MediaPipe Hand Landmarker → Normalised landmarks →
scikit-learn RandomForest classifier → gesture name + meaning

MediaPipe is pretrained and is only used to extract landmarks.
The custom classifier is trained only on the gestures you collect.

## Requirements

- Python 3.8+
- Tkinter (usually bundled with Python)
- OpenCV, MediaPipe (0.10.35), NumPy, scikit-learn, joblib, Pillow, pywebview

## Installation

1. Clone or download this project.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the application:

   ```bash
   python main.py
   ```

## Usage

### Live Detection

1. Open the **Live Detection** tab.
2. Click **Start Camera**.
3. Show your hand to the webcam. The recognised gesture name, its meaning,
   and confidence appear on the right side of the camera feed.
4. Click **Stop Camera** when finished.

### Train Gestures

1. Open the **Train Gestures** tab.
2. Enter a gesture name and meaning, then click **Save Gesture**.
3. Click **Start Collection** and show the gesture to the webcam to collect
   samples (the sample count increases).
4. Click **Stop Collection** when you have enough samples.
5. Repeat for additional gestures (at least two are required).
6. Click **Train Model** to train and save the classifier locally.
7. Switch to **Live Detection** to recognise your new gestures.

You can also delete gestures from the registered gestures list.

### School Logo

Place your school logo as `assets/school_logo.png` to display it in the
header. Until then, a placeholder box is shown.

## Data Storage

All data is saved locally under the `data/` folder:

- `data/gestures.json` – hand gesture names and meanings
- `data/samples/<name>.json` – hand gesture training samples
- `data/models/gesture_model.joblib` – trained hand gesture classifier

Data remains available after restarting. No internet, databases, or paid
APIs are used.

## Project Structure

```text
HastaVak/
├── main.py
├── api.py                  # Python ↔ JS bridge (pywebview)
├── requirements.txt
├── README.md
├── web/
│   ├── index.html          # Frontend HTML
│   ├── style.css           # Frontend styles
│   └── app.js              # Frontend logic
├── vision/
│   ├── camera.py           # Threaded webcam access (OpenCV)
│   ├── hand_detector.py    # MediaPipe hand landmark detection
│   └── landmark_processor.py  # Normalised landmark features
├── gesture/
│   ├── sample_collector.py # Sample collection & gestures.json
│   ├── trainer.py          # RandomForest training & joblib save/load
│   └── recognizer.py       # Live gesture recognition
├── assets/
│   └── .gitkeep            # Drop school_logo.png here
└── data/
    ├── gestures.json
    ├── samples/
    └── models/
```

## Notes

- The webcam is released properly when stopped or when the app closes.
- If no hand is detected or a gesture is not recognised confidently, the
  app displays appropriate status messages.
- No internet, databases, or paid APIs are used.

## Created by

**Venkata Vishnu**

HastaVak (हस्तवाक्) – Turning Gestures into Words.

ABHA Science Fair 2026

Sri Kanchi Kamakoti Sankara Vidyalaya

Date: 22 December 2026
