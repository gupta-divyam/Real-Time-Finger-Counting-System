# Real-Time Finger Counting System

A webcam-based computer vision application that detects up to two hands and estimates the number of raised fingers using 21 landmarks per hand.

## Features

- Live hand landmark detection and visualization
- Finger counting from 0 to 10
- OpenCV webcam display
- MediaPipe Hand Landmarker API

## Setup

The adapted version targets Python 3.14 and MediaPipe 0.10.35.

```bash
python3 -m pip install -r requirements.txt
curl -L https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -o hand_landmarker.task
python3 main.py
```

Run these commands from the project directory after adding `main.py`. Allow camera access in macOS System Settings > Privacy & Security > Camera if prompted. Press Q to exit.

## Limitations

The finger-counting heuristic works best with upright hands facing the camera. End-to-end webcam operation has not yet been verified on the target Mac.

## Attribution

Original application: Jyothsna Gurram (BTech CSE - AIML). This adaptation migrates the legacy MediaPipe Solutions API to Hand Landmarker for Python 3.14 compatibility, with AI-assisted modifications. Original source redistribution permissions must be verified before uploading the adapted source code.
