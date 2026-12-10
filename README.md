# HastaVak (हस्तवाक्)

Turning Gestures into Words.

A simple, lightweight desktop application for hand gesture recognition,
built for the ABHA Science Fair 2026 at Sri Kanchi Kamakoti Sankara
Vidyalaya.

## Features

1. **Live Detection** – Detect hand gestures through your webcam and see
   their assigned meaning and prediction confidence in real time.
2. **Train Gestures** – Teach the app new gestures by collecting webcam
   samples, then train a local classifier to recognise them.

## How it works

Webcam → OpenCV → MediaPipe (hand landmarks) → Normalised features →
scikit-learn RandomForest classifier → gesture name + meaning

MediaPipe is pretrained and is only used to extract landmarks. The custom
classifier is trained only on the gestures you collect.

## Requirements

- Python 3.8+
- Tkinter (usually bundled with Python)
- OpenCV, MediaPipe, NumPy, scikit-learn, joblib, Pillow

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
   and confidence appear on screen.
4. Click **Stop Camera** when finished.

### Train Gestures

1. Open the **Train Gestures** tab.
2. Enter a gesture name and its meaning, then click **Save Gesture**.
3. Click **Start Collection** and show the gesture to the webcam repeatedly
   to collect samples (the sample count increases).
4. Click **Stop Collection** when you have enough samples.
5. Repeat for additional gestures (at least two are required).
6. Click **Train Model** to train and save the classifier locally.
7. Switch to **Live Detection** to recognise your new gestures.

Data (gesture meanings, samples, and the trained model) is saved locally
under the `data/` folder and remains available after restarting.

## Project structure

```text
HastaVak/
├── main.py
├── requirements.txt
├── README.md
├── ui/
│   ├── __init__.py
│   └── app.py          # Tkinter interface
├── vision/
│   ├── __init__.py
│   ├── camera.py       # Threaded webcam access (OpenCV)
│   ├── hand_detector.py# MediaPipe hand landmark detection
│   └── landmark_processor.py  # Normalised landmark features
├── gesture/
│   ├── __init__.py
│   ├── sample_collector.py    # Sample collection & gestures.json
│   ├── trainer.py             # RandomForest training & joblib save/load
│   └── recognizer.py          # Live gesture recognition
└── data/
    ├── gestures.json
    ├── samples/
    └── models/
```

## Notes

- The webcam is released properly when stopped or when the app closes.
- If no hand is detected or a gesture is not recognised confidently, the
  app displays "No hand detected" or "Unknown Gesture".
- No internet, databases, or paid APIs are used.
