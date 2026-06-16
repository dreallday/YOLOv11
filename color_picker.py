"""
color_picker.py - Sample exact HSV values from RuneLite tile markers

HOW TO USE:
  1. Run this script: python color_picker.py
  2. Hover your mouse over the center of each colored tile marker in-game.
  3. The terminal will print H/S/V values every second.
  4. Note down the values for each object, then press F12 to stop.

Copy the printed values into osrs_bot.py using +-8 on H and full S/V range.
"""

import mss
import numpy as np
import cv2
import pyautogui
import time
import keyboard

print("Hover over each tile marker. Values print every second. F12 to stop.\n")
print(f"{'Object':<16}  {'Screen XY':<16}  {'H':>4}  {'S':>4}  {'V':>4}  {'hex':>8}")
print("-" * 62)

stop = False
keyboard.add_hotkey("F12", lambda: globals().update(stop=True))

with mss.mss() as sct:
    monitor = sct.monitors[1]
    while not stop:
        x, y = pyautogui.position()
        # grab a 5x5 patch around the cursor
        region = {"top": y - 2, "left": x - 2, "width": 5, "height": 5}
        raw    = sct.grab(region)
        patch  = cv2.cvtColor(np.array(raw), cv2.COLOR_BGRA2BGR)
        hsv    = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h  = int(hsv[:, :, 0].mean())
        s  = int(hsv[:, :, 1].mean())
        v  = int(hsv[:, :, 2].mean())
        # convert center pixel back to hex
        bgr   = patch[2, 2]
        hexc  = "#{:02X}{:02X}{:02X}".format(int(bgr[2]), int(bgr[1]), int(bgr[0]))
        print(f"{'(hover here)':<16}  {str((x,y)):<16}  {h:>4}  {s:>4}  {v:>4}  {hexc:>8}", end="\r")
        time.sleep(0.1)

print("\nDone.")
keyboard.unhook_all()
