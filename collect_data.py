"""
collect_data.py - Training data collector for OSRS bot

HOW TO USE:
  1. Open the game and get into a state where the object you want is on screen.
  2. Run this script: python collect_data.py
  3. Press SPACE to capture the current frame.
  4. Press F12 to stop.

If best.pt exists, each capture also runs YOLO detection and prints which
classes were found (and which were missing) so you know what to label.

Saves screenshots to ./training_data/raw/<timestamp>.png

Classes to label:
  bank, bank_empty, bank_not_empty, broken_wheel, hopper,
  inventory_empty, inventory_full, inventory_not_full,
  node_empty, node_full, sack_empty, sack_full
"""

import mss
import cv2
import numpy as np
import keyboard
import time
import os
from datetime import datetime

SAVE_DIR = os.path.join(os.path.dirname(__file__), "training_data", "raw")
os.makedirs(SAVE_DIR, exist_ok=True)

GAME_MAX_Y      = 1390
YOLO_MODEL_PATH = os.path.join(os.path.dirname(__file__), "best.pt")
YOLO_CONF       = 0.40   # lower than bot threshold to catch borderline hits

ALL_CLASSES = [
    "bank", "bank_empty", "bank_not_empty", "broken_wheel", "hopper",
    "inventory_empty", "inventory_full", "inventory_not_full",
    "node_empty", "node_full", "sack_empty", "sack_full",
]

# Load YOLO model if available
model = None
if os.path.exists(YOLO_MODEL_PATH):
    try:
        from ultralytics import YOLO
        model = YOLO(YOLO_MODEL_PATH)
        print(f"[YOLO] Model loaded - detection active")
    except ImportError:
        print("[YOLO] ultralytics not installed - detection disabled")
else:
    print("[YOLO] best.pt not found - detection disabled (capture only)")

print("=" * 50)
print("  OSRS Data Collector")
print("=" * 50)
print(f"Saving to: {SAVE_DIR}")
print("SPACE = capture frame + detect")
print("F12   = stop\n")

count = 0
stop  = False

def on_stop():
    global stop
    stop = True

keyboard.add_hotkey("F12", on_stop)


def run_detection(img):
    """Run YOLO on img, print a hit/miss summary, and save annotated output."""
    results = model(img, verbose=False, conf=YOLO_CONF)[0]
    found   = {c: [] for c in ALL_CLASSES}
    for box in results.boxes:
        label = results.names[int(box.cls)]
        conf  = float(box.conf)
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        if label in found:
            found[label].append((conf, cx, cy))

    hits   = [(c, found[c]) for c in ALL_CLASSES if found[c]]
    misses = [c for c in ALL_CLASSES if not found[c]]

    if hits:
        for cls, detections in hits:
            for conf, cx, cy in detections:
                print(f"       [OK]  {cls:<22} conf={conf:.2f}  ({cx},{cy})")
    if misses:
        print(f"       [--]  not detected: {', '.join(misses)}")

    # Overwrite test_output.png for a quick glance
    annotated = results.plot()
    test_out  = os.path.join(os.path.dirname(__file__), "test_output.png")
    cv2.imwrite(test_out, annotated)


if __name__ == "__main__":
    with mss.mss() as sct:
        monitor     = sct.monitors[1]
        game_monitor = {
            "top":    monitor["top"],
            "left":   monitor["left"],
            "width":  monitor["width"],
            "height": min(monitor["height"], GAME_MAX_Y),
        }

        while not stop:
            if keyboard.is_pressed("space"):
                raw  = sct.grab(game_monitor)
                img  = cv2.cvtColor(np.array(raw), cv2.COLOR_BGRA2BGR)
                ts   = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                path = os.path.join(SAVE_DIR, f"{ts}.png")
                cv2.imwrite(path, img)
                count += 1
                print(f"[{count:04d}] Saved {os.path.basename(path)}")
                if model is not None:
                    run_detection(img)
                time.sleep(0.5)
            else:
                time.sleep(0.05)

    print(f"\nDone - {count} frames saved to {SAVE_DIR}")
    keyboard.unhook_all()
