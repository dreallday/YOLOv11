"""
test_yolo.py - Live YOLO detection viewport for OSRS bot

Opens a resizable window showing the game screen with bounding boxes drawn
in real time. Also prints a hit/miss summary to the terminal each frame.

Controls:
  +  /  =    increase confidence threshold
  -          decrease confidence threshold
  ESC / F12  quit

Usage:
    python test_yolo.py
"""

import os
import time
import cv2
import numpy as np
import mss
import pyautogui

try:
    import keyboard
except ImportError:
    print("pip install keyboard")
    exit(1)

try:
    from ultralytics import YOLO
except ImportError:
    print("pip install ultralytics")
    exit(1)

# ---------------------------------------------------------------------------
YOLO_MODEL_PATH = os.path.join(os.path.dirname(__file__), "best.pt")
YOLO_CONF       = 0.40
GAME_MAX_Y      = 1390
WINDOW_SCALE    = 0.5    # display at 50% of native resolution - change to taste
REFRESH_RATE    = 0.3    # seconds between frames

ALL_CLASSES = [
    "bank", "bank_empty", "bank_not_empty", "broken_wheel", "hopper",
    "inventory_empty", "inventory_full", "inventory_not_full",
    "node_empty", "node_full", "sack_empty", "sack_full",
]
# ---------------------------------------------------------------------------

if not os.path.exists(YOLO_MODEL_PATH):
    print(f"ERROR: {YOLO_MODEL_PATH} not found. Copy best.pt here first.")
    exit(1)

model = YOLO(YOLO_MODEL_PATH)
print(f"Model loaded: {YOLO_MODEL_PATH}")
print(f"Classes in model: {list(model.names.values())}")
print()
print("Controls:  +/= raise threshold  |  - lower threshold  |  ESC or F12 quit")
print("-" * 60)

conf    = [YOLO_CONF]
stop    = [False]

def on_f12():
    stop[0] = True

keyboard.add_hotkey("F12", on_f12)


def capture():
    with mss.mss() as sct:
        mon = sct.monitors[1]
        region = {
            "top":    mon["top"],
            "left":   mon["left"],
            "width":  mon["width"],
            "height": min(mon["height"], GAME_MAX_Y),
        }
        raw = sct.grab(region)
    bgra = np.frombuffer(raw.raw, dtype=np.uint8).reshape(raw.height, raw.width, 4)
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)


def run_detection(img):
    results = model(img, verbose=False, conf=conf[0])[0]
    found   = {c: [] for c in ALL_CLASSES}
    for box in results.boxes:
        label = results.names[int(box.cls)]
        c_val = float(box.conf)
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        if label in found:
            found[label].append((c_val, cx, cy))
    return results.plot(), found


def print_summary(found):
    hits   = [(c, found[c]) for c in ALL_CLASSES if found[c]]
    misses = [c for c in ALL_CLASSES if not found[c]]
    # Clear previous summary lines (12 classes + 2 header lines)
    print(f"\033[A" * (len(ALL_CLASSES) + 3), end="")
    print(f"  conf threshold: {conf[0]:.2f}                          ")
    print(f"  {'CLASS':<24} {'STATUS'}")
    print(f"  {'-'*45}")
    for cls in ALL_CLASSES:
        if found[cls]:
            best_conf = max(c for c, _, _ in found[cls])
            cx = found[cls][0][1]
            cy = found[cls][0][2]
            print(f"  [OK]  {cls:<22} conf={best_conf:.2f}  ({cx},{cy})    ")
        else:
            print(f"  [--]  {cls:<22} not detected              ")


if __name__ == "__main__":
    cv2.namedWindow("YOLO Detection", cv2.WINDOW_NORMAL)

    # Print blank lines so the summary has room to overwrite
    print("\n" * (len(ALL_CLASSES) + 3))

    while not stop[0]:
        img       = capture()
        annotated, found = run_detection(img)
        print_summary(found)

        # Resize for display
        h, w = annotated.shape[:2]
        display = cv2.resize(annotated, (int(w * WINDOW_SCALE), int(h * WINDOW_SCALE)))
        cv2.imshow("YOLO Detection", display)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:             # ESC
            break
        elif key in (ord("+"), ord("=")):
            conf[0] = min(conf[0] + 0.05, 0.95)
        elif key == ord("-"):
            conf[0] = max(conf[0] - 0.05, 0.10)

        time.sleep(REFRESH_RATE)

    cv2.destroyAllWindows()
    keyboard.unhook_all()
    print("\nExited.")
