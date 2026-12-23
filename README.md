# hand_mouse

A hand-controlled mouse for macOS/Linux/Windows, written in Python.

It uses your webcam + MediaPipe hand tracking to move the real cursor with your
index finger, click by pinching, scroll with two fingers, and drag by holding a
pinch. Built in stages (stages 1-6 are all in `hand_mouse.py`).

## Requirements

- Python 3.10 - 3.12
- A webcam
- macOS: Camera access for the terminal, and Accessibility / Screen Control
  access for whatever app runs the script (needed by PyAutoGUI).

## Setup

```bash
cd hand_mouse
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The MediaPipe hand model (`hand_landmarker.task`) must be in this folder next to
`hand_mouse.py`. If it is missing, download it:

```bash
curl -L -o hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

## Run

```bash
source .venv/bin/activate
python hand_mouse.py
```

A window shows the webcam feed with the hand skeleton and a status text. Press
`q` in the window to quit. PyAutoGUI's fail-safe stays on: slam the mouse into a
screen corner to abort.

## Gestures

| Gesture | Action |
| --- | --- |
| Index fingertip moves | Cursor moves (smoothed) |
| Thumb + index pinch | Left press: quick pinch = click, hold = drag |
| Thumb + middle pinch | Right click |
| Index + middle fingers together, move up/down | Scroll |

## Tunable constants (top of `hand_mouse.py`)

- `SMOOTHING` - cursor smoothing. Jumpy cursor: raise it. Too slow/laggy: lower it.
- `ACTIVE_MARGIN` - px inset of the active box. Smaller = less arm movement to
  reach the screen edges.
- `PINCH_DISTANCE` - how close the fingers must be to count as a pinch. Clicks
  fire by accident: lower it. Clicks never fire: raise it.
- `CLICK_COOLDOWN` - seconds between right clicks.
- `SCROLL_GAIN` - scroll speed. Slow: raise it. Too fast: lower it.

## Notes

- The camera view is mirrored with `cv2.flip(frame, 1)` so it feels like a mirror.
  If your camera already delivers mirrored frames, remove that line.
- On macOS, if the cursor does not move, check System Settings ->
  Privacy & Security -> Accessibility for your terminal app.
