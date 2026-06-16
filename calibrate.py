"""
Calibration helper - run this BEFORE the main bot to check that
circles are being detected correctly on your screen.

Usage:
    python calibrate.py

It takes a screenshot, draws detected circles on it, and saves
the result as 'calibration_output.png' so you can inspect it.

Legend:
  GREEN outline  = available (will be clicked by the bot)
  YELLOW outline = depleted (yellow circle - bot will switch away)
  RED outline    = unrecognised / ambiguous circle
  Yellow cross   = screen centre (bot prefers circles closest to this)

Adjust HSV thresholds in osrs_bot.py if detection is off.
"""

import cv2
import numpy as np
import mss
import pyautogui
import time

# ---- keep these in sync with osrs_bot.py ----
FULL_GREEN_LOWER      = np.array([30,  40,  30])
FULL_GREEN_UPPER      = np.array([63, 255, 255])
ANY_GREEN_LOWER       = np.array([30,  40,  30])
ANY_GREEN_UPPER       = np.array([63, 255, 255])
YELLOW_LOWER          = np.array([12, 100, 150])
YELLOW_UPPER          = np.array([30, 255, 255])
FULL_GREEN_THRESHOLD  = 0.15
YELLOW_DEPLETED_THRESHOLD = 0.10
MIN_RADIUS            = 6
MAX_RADIUS            = 55
SCAN_REGION           = None  # (x, y, w, h) or None for full screen
# ---------------------------------------------


def capture_screen(region=None):
    with mss.mss() as sct:
        monitor = (
            {"top": region[1], "left": region[0], "width": region[2], "height": region[3]}
            if region else sct.monitors[1]
        )
        raw = sct.grab(monitor)
        img = np.array(raw)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)


def main():
    print("Taking screenshot in 2 seconds - switch to the game now...")
    time.sleep(2)

    img = capture_screen(SCAN_REGION)
    output = img.copy()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Build masks
    any_green  = cv2.inRange(hsv, ANY_GREEN_LOWER,  ANY_GREEN_UPPER)
    full_green = cv2.inRange(hsv, FULL_GREEN_LOWER, FULL_GREEN_UPPER)
    yellow     = cv2.inRange(hsv, YELLOW_LOWER,     YELLOW_UPPER)

    # Also scan for yellow circle candidates separately
    yellow_clean = cv2.morphologyEx(yellow, cv2.MORPH_OPEN,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    yellow_clean = cv2.morphologyEx(yellow_clean, cv2.MORPH_DILATE,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    any_green = cv2.morphologyEx(any_green, cv2.MORPH_OPEN,   kernel)
    any_green = cv2.morphologyEx(any_green, cv2.MORPH_DILATE, kernel)

    # Combine green + yellow candidates for contour search
    combined = cv2.bitwise_or(any_green, yellow_clean)
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    screen_w, screen_h = pyautogui.size()
    cx_screen = screen_w // 2
    cy_screen = screen_h // 2
    offset_x = SCAN_REGION[0] if SCAN_REGION else 0
    offset_y = SCAN_REGION[1] if SCAN_REGION else 0

    found_green = 0
    found_yellow = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 30:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim == 0:
            continue
        circularity = 4 * np.pi * area / (perim ** 2)
        if circularity < 0.45:
            continue

        (x, y), r = cv2.minEnclosingCircle(cnt)
        x, y, r = int(x), int(y), int(r)
        if not (MIN_RADIUS <= r <= MAX_RADIUS):
            continue

        circle_mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.circle(circle_mask, (x, y), r, 255, -1)
        total        = cv2.countNonZero(circle_mask)
        green_pixels = cv2.countNonZero(cv2.bitwise_and(full_green, circle_mask))
        yellow_pixels = cv2.countNonZero(cv2.bitwise_and(yellow,    circle_mask))

        green_ratio  = green_pixels  / total if total else 0
        yellow_ratio = yellow_pixels / total if total else 0

        sx  = x + offset_x
        sy  = y + offset_y
        dist = int(((sx - cx_screen) ** 2 + (sy - cy_screen) ** 2) ** 0.5)

        if green_ratio >= FULL_GREEN_THRESHOLD:
            color = (0, 220, 0)
            label = f"AVAIL g={green_ratio:.2f}"
            found_green += 1
        elif yellow_ratio >= YELLOW_DEPLETED_THRESHOLD:
            color = (0, 200, 255)
            label = f"DEPLETED y={yellow_ratio:.2f}"
            found_yellow += 1
        else:
            color = (60, 60, 200)
            label = f"? g={green_ratio:.2f} y={yellow_ratio:.2f}"

        cv2.circle(output, (x, y), r, color, 2)
        cv2.circle(output, (x, y), 3, color, -1)
        cv2.putText(output, label,           (x - r, y - r - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
        cv2.putText(output, f"dist={dist}px", (x - r, y + r + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1)

    # Draw screen centre crosshair
    img_h, img_w = img.shape[:2]
    mid_x = cx_screen - offset_x
    mid_y = cy_screen - offset_y
    cv2.drawMarker(output, (mid_x, mid_y), (0, 255, 255), cv2.MARKER_CROSS, 30, 2)

    cv2.imwrite("calibration_output.png", output)
    print(f"Done - found {found_green} available (green), {found_yellow} depleted (yellow).")
    print("Saved: calibration_output.png")
    print("  GREEN outline  = available - bot will click these")
    print("  YELLOW outline = depleted  - bot will switch away from these")
    print("  RED outline    = ambiguous - ignored by bot")
    print("  Yellow cross   = screen centre - bot prefers circles closest to this")


if __name__ == "__main__":
    main()
