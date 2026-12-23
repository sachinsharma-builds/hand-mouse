"""
Hand-controlled mouse (stages 1-6).

What it does:
- Shows the webcam video in a window (press "q" to quit).
- Detects one hand with MediaPipe and draws its 21 landmarks.
- Moves the real cursor with the index fingertip, smoothed.
- Pinch thumb+index = left button (quick pinch = click, held = drag).
- Pinch thumb+middle = right click (with cooldown).
- Index + middle fingers together, moving up/down = scroll.

Requires hand_landmarker.task (in the same folder).
"""
import math
import time

import cv2
import pyautogui
from mediapipe.tasks.python.core import base_options as base_options_module
from mediapipe.tasks.python.vision import hand_landmarker as hand_landmarker_module
from mediapipe.tasks.python.vision.core import image as image_module
from mediapipe.tasks.python.vision.core import vision_task_running_mode as running_mode_module

# Safety: keep PyAutoGUI's fail-safe (slam mouse to a screen corner to abort)
# and make it act immediately (no artificial delay between commands).
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

MODEL_PATH = "hand_landmarker.task"

# ---- Tuning constants (adjust these to change cursor feel / reach / clicks) ----
SMOOTHING = 10.0       # new = old + (target - old) / SMOOTHING (higher = smoother/lazier)
ACTIVE_MARGIN = 100    # px inset from the screen edges; the cursor stays inside this box
PINCH_DISTANCE = 0.05  # normalized distance below which thumb + finger counts as a pinch
CLICK_COOLDOWN = 0.5   # seconds; minimum time between two right clicks
SCROLL_GAIN = 100.0    # finger movement (normalized) -> scroll units (higher = faster scroll)

# Names from mediapipe's own modules (kept short for readability)
_BaseOptions = base_options_module.BaseOptions
_HandLandmarkerOptions = hand_landmarker_module.HandLandmarkerOptions
_RunningMode = running_mode_module.VisionTaskRunningMode


def create_landmarker():
    """Create a HandLandmarker in VIDEO running mode."""
    options = _HandLandmarkerOptions(
        base_options=_BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=_RunningMode.VIDEO,
    )
    return hand_landmarker_module.HandLandmarker.create_from_options(options)


def draw_landmarks(frame, hand_landmarks):
    """Draw the 21 landmarks (green dots) and the hand skeleton (white lines)."""
    h, w = frame.shape[:2]
    for lm in hand_landmarks:
        x = int(lm.x * w)
        y = int(lm.y * h)
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
    # Standard hand skeleton connections (indices into the 21 landmarks)
    connections = [
        (0, 1), (0, 2), (0, 3), (0, 4),
        (1, 5), (2, 6), (3, 7), (4, 8),
        (5, 9), (6, 10), (7, 11), (8, 12),
        (9, 13), (10, 14), (11, 15), (12, 16),
        (13, 17), (14, 18), (15, 19), (16, 20),
    ]
    for a, b in connections:
        p1 = hand_landmarks[a]
        p2 = hand_landmarks[b]
        cv2.line(frame, (int(p1.x * w), int(p1.y * h)),
                 (int(p2.x * w), int(p2.y * h)), (0, 255, 255), 1)


def distance(a, b):
    """Euclidean distance between two landmarks (normalized 0..1 coordinates)."""
    return math.hypot(a.x - b.x, a.y - b.y)


def finger_extended(hand, tip, pip):
    """A finger is extended when its tip is above (smaller y than) its middle joint."""
    return hand[tip].y < hand[pip].y


def move_cursor(tip, cur_x, cur_y):
    """Map the fingertip onto the screen (inside the active box), smooth, and move."""
    screen_w, screen_h = pyautogui.size()
    tx = ACTIVE_MARGIN + tip.x * (screen_w - 2 * ACTIVE_MARGIN)
    ty = ACTIVE_MARGIN + tip.y * (screen_h - 2 * ACTIVE_MARGIN)
    # smoothing: new = old + (target - old) / SMOOTHING
    cur_x = cur_x + (tx - cur_x) / SMOOTHING
    cur_y = cur_y + (ty - cur_y) / SMOOTHING
    pyautogui.moveTo(cur_x, cur_y)
    return cur_x, cur_y


def main():
    cap = cv2.VideoCapture(0)  # default webcam
    if not cap.isOpened():
        print("No camera found")
        return

    # Cursor starts at its current screen position
    cur_x, cur_y = pyautogui.position()

    # Gesture bookkeeping across frames
    last_click = 0.0            # time of the last right click
    was_pinching_left = False  # pinch states on the previous frame
    was_pinching_right = False
    prev_scroll_y = None       # last mid-finger y while scrolling
    scroll_accum = 0.0         # leftover scroll amount (scroll takes ints)

    ts = 0
    with create_landmarker() as landmarker:
        cv2.namedWindow("Hand Mouse")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)  # mirror horizontally
                # MediaPipe wants RGB; cv2 gives BGR
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = image_module.Image(image_module.ImageFormat.SRGB, rgb)
                result = landmarker.detect_for_video(img, ts)
                ts += 30  # ms; any increasing timestamp works

                # result.hand_landmarks is a list of hands; take the first one
                if result.hand_landmarks and len(result.hand_landmarks) > 0:
                    hand = result.hand_landmarks[0]
                    draw_landmarks(frame, hand)

                    # Index fingertip (landmark 8), normalized 0..1 coordinates
                    tip = hand[8]
                    h, w = frame.shape[:2]
                    print(f"index fingertip: x={tip.x * w:.1f}, y={tip.y * h:.1f}")

                    # Pinches: thumb tip = 4, index tip = 8, middle tip = 12
                    pinch_left = distance(hand[4], hand[8]) < PINCH_DISTANCE
                    pinch_right = distance(hand[4], hand[12]) < PINCH_DISTANCE
                    now = time.time()

                    if pinch_left:
                        # Left pinch = left button held:
                        # press on pinch start, move while held (drag), release at the end.
                        if not was_pinching_left:
                            pyautogui.mouseDown()  # start of a click/drag
                            status = "press"
                        else:
                            status = "drag"
                        cur_x, cur_y = move_cursor(tip, cur_x, cur_y)  # drag the selection
                    else:
                        if was_pinching_left:
                            pyautogui.mouseUp()  # end of the click/drag
                            status = "release"
                        else:
                            status = None

                    if pinch_right and not was_pinching_right and now - last_click > CLICK_COOLDOWN:
                        # right pinch just started (edge) and cooldown elapsed
                        pyautogui.rightClick()
                        last_click = now
                        status = "right click"

                    # Two-finger scroll: index + middle extended, ring + pinky folded
                    index_up = finger_extended(hand, 8, 6)
                    middle_up = finger_extended(hand, 12, 10)
                    ring_up = finger_extended(hand, 16, 14)
                    pinky_up = finger_extended(hand, 20, 18)
                    scrolling = index_up and middle_up and not ring_up and not pinky_up

                    if not pinch_left and not pinch_right and scrolling:
                        # move up/down scrolls; track the midpoint of the two tips
                        mid_y = (hand[8].y + hand[12].y) / 2
                        if prev_scroll_y is not None:
                            # up (smaller y) = positive scroll
                            scroll_accum += (prev_scroll_y - mid_y) * SCROLL_GAIN
                            step = int(scroll_accum)
                            if step != 0:
                                pyautogui.scroll(step)
                                scroll_accum -= step
                        prev_scroll_y = mid_y
                        status = "scroll"
                    else:
                        prev_scroll_y = None
                        scroll_accum = 0.0

                        # Plain move: only when the hand is open (no pinch, no scroll)
                        if not pinch_left and not pinch_right:
                            cur_x, cur_y = move_cursor(tip, cur_x, cur_y)
                            status = status or "moving"

                    if status is None:
                        status = "moving"
                    was_pinching_left = pinch_left
                    was_pinching_right = pinch_right
                else:
                    print("no hand detected")
                    status = "no hand"
                    was_pinching_left = False
                    was_pinching_right = False
                    prev_scroll_y = None
                    scroll_accum = 0.0

                # On-screen status text
                cv2.putText(frame, status, (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                cv2.imshow("Hand Mouse", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
