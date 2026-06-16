"""
OSRS Motherlode Mine Bot
--------------------------
Automates the full Motherlode Mine loop:

  1. MINE    - click green-highlighted ore veins until inventory full
  2. HOPPER  - deposit pay-dirt into the hopper
  3. WHEEL   - fix the water wheel if it is broken (highlighted)
  4. SACK    - collect cleaned ore from the sack (only highlighted when full)
  5. BANK    - bank the ore, then repeat

Circle states:
  Green (any shade) = vein available, keep mining
  Yellow            = vein depleted, switch to next

Viewport movement is handled by re-detecting all circles from scratch
every frame - no fixed screen coordinates are tracked.

HOW TO STOP:
  - Press F12 at any time  (configurable via STOP_HOTKEY below)
  - Move mouse to TOP-LEFT corner  (pyautogui failsafe)
  - Ctrl+C in the terminal

Requirements:
    pip install pyautogui opencv-python numpy mss keyboard
"""

import cv2
import numpy as np
import pyautogui
import mss
import time
import random
import threading
import os
from dataclasses import dataclass
from typing import Optional, List

try:
    import keyboard
    KEYBOARD_AVAILABLE = True
except ImportError:
    KEYBOARD_AVAILABLE = False
    print("[WARNING] 'keyboard' library not found. F12 hotkey disabled.")
    print("          Install it with:  pip install keyboard")

# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------
pyautogui.FAILSAFE = True   # Move mouse to top-left corner to kill the bot
pyautogui.PAUSE = 0.05      # Small pause between pyautogui calls

# ---------------------------------------------------------------------------
# Config - tweak these to match your setup
# ---------------------------------------------------------------------------

# Hotkey to stop the bot instantly (requires the 'keyboard' library)
STOP_HOTKEY = "F12"

# How green a circle must be (0.0 - 1.0) to be considered "available"
# Covers all three good states (good_1: bright, good_2: dark half-fill, good_3: dim outline)
FULL_GREEN_THRESHOLD = 0.15

# Fraction of yellow pixels (V>=80) within the target area that triggers a switch.
# Set low (0.10) so the bot switches as soon as darker yellow begins to appear
# (regenerating node) - not just when the circle is fully bright yellow.
# Increase this value if you get false positives; decrease if the bot switches too late.
YELLOW_DEPLETED_THRESHOLD = 0.10

# Seconds between screen scans
SCAN_INTERVAL = 0.4

# Re-click the same object after this many seconds (keeps the action going)
RECLICK_AFTER = 18.0

# Max pixels a circle can drift between frames (due to viewport movement)
# before the bot considers it a different/lost circle
MAX_TRACKING_DRIFT = 90

# Mouse movement duration range (seconds) - feels more human
MOVE_DURATION_MIN = 0.12
MOVE_DURATION_MAX = 0.28

# Click jitter in pixels (randomises exact click position slightly)
CLICK_JITTER = 4

# Minimum and maximum circle radius to look for (pixels)
MIN_RADIUS = 6
MAX_RADIUS = 55

# HSV range for available (good) green circles.
# Calibrated to cover all three good states:
#   good_1 (bright full):      H 30-60, S 66-255, V 24-236  | image ratio 0.22
#   good_2 (dark half-filled): H 30-59, S 100-255,V 30-235  | image ratio 0.54
#   good_3 (dim outline):      H 30-60, S 61-255, V 24-230  | image ratio 0.28
# Depleted (yellow) gives 0.00 green ratio with these thresholds - no crossover.
FULL_GREEN_LOWER = np.array([30, 40, 30])
FULL_GREEN_UPPER = np.array([63, 255, 255])

# Same range reused for contour candidate detection
ANY_GREEN_LOWER = np.array([30, 40, 30])
ANY_GREEN_UPPER = np.array([63, 255, 255])

# HSV range for yellow circles = depleted resource
# Calibrated from your depleted.jpg:
#   Bright yellow: H 20-25, S 113-255, V 150-255  |  mean HSV [23, 232, 221]
#   Dark yellow:   H 13-23, S 128-255, V  28-149  |  mean HSV [19, 227,  43]
# V minimum raised to 150 to exclude both dark ground texture (V~48)
# and mid-dark brownish pixels (V 80-149) that share the yellow hue.
# The depleted circle has 38% of its yellow pixels at V>=150, so the
# YELLOW_DEPLETED_THRESHOLD of 0.10 is still easily exceeded.
YELLOW_LOWER = np.array([12, 100, 150])
YELLOW_UPPER = np.array([30, 255, 255])

# HSV range for the blue "Click here to continue" text in inventory-full dialog
# Calibrated from full.jpg: H 121-129, S 81-244, V 88-255
DIALOG_BLUE_LOWER = np.array([119, 120, 80])
DIALOG_BLUE_UPPER = np.array([131, 255, 255])

# Minimum blue pixels required - set high enough to avoid false positives
# from the bank outline (which is also blue but a much larger blob)
DIALOG_MIN_PIXELS = 200

# The inventory-full dialog appears in the bottom-LEFT of the screen.
# These fractions define that region - only pixels inside it are checked.
# Adjust if your game window is a different size/position.
DIALOG_LEFT_FRACTION   = 0.35   # leftmost 35% of screen width
DIALOG_BOTTOM_FRACTION = 0.30   # bottom 30% of screen height

# Minimum seconds between consecutive dialog dismissals
DIALOG_COOLDOWN = 6.0

# The full-sack indicator appears in the bottom-LEFT of the screen.
# Sack detection is restricted to this region so objects elsewhere on screen
# with similar red tones cannot trigger a false bank trip.
SACK_LEFT_FRACTION   = 0.30   # leftmost 30% of screen width
SACK_BOTTOM_FRACTION = 0.35   # bottom 35% of screen height

# Restrict scanning to the game area only.
# Anything at or below GAME_MAX_Y is outside the game window (taskbar, desktop, etc.)
# and should never be scanned for objects, circles, or dialogs.
GAME_MAX_Y = 1390
_screen_w, _ = pyautogui.size()
SCAN_REGION = (0, 0, _screen_w, GAME_MAX_Y)

# ---------------------------------------------------------------------------
# Object highlight colours  (calibrated from your outline images)
# ---------------------------------------------------------------------------

# Hopper - solid purple tile marker #9801FB
# separate_colors.jpg: H 135-140, S mean=253, V mean=251
# OpenCV HSV: H ~138, S ~253, V ~251
HOPPER_LOWER = np.array([130, 200, 200])
HOPPER_UPPER = np.array([145, 255, 255])
HOPPER_MIN_PIXELS = 60

# Broken water wheel - cyan/teal outline
# broken_wheel_outline.jpg: H 85-108, S 86-212, V 107-148  |  mean [90, 184, 139]
# Broken water wheel - lime green tile marker #1ADB71
# separate_colors.jpg: H 70-75, S mean=224, V mean=219
# OpenCV HSV: H ~72, S ~224, V ~219
# Sits cleanly above ore-vein green (H max 63) and below cyan (H 83+).
WHEEL_LOWER = np.array([67, 180, 180])
WHEEL_UPPER = np.array([78, 255, 255])
WHEEL_MIN_PIXELS = 300  # fallback colour-detection threshold (kept as safety net)

# Edge-based template matching for the broken wheel.
# Matching on edges makes detection colour-independent - works with any RuneLite
# highlight colour and is unaffected by lighting or ground texture.
# Score range: 0.0 (no match) to 1.0 (perfect). 0.35 is deliberately loose
# because real-game edges are noisier than the clean reference image.
WHEEL_TEMPLATE_PATHS  = [
    os.path.join(os.path.dirname(__file__), "ref_images", "broken_wheel_outline.jpg"),
]
WHEEL_MATCH_THRESHOLD = 0.35
WHEEL_CANNY_LO        = 50
WHEEL_CANNY_HI        = 150

def _load_wheel_templates():
    templates = []
    for path in WHEEL_TEMPLATE_PATHS:
        img = cv2.imread(path)
        if img is None:
            print(f"[WARNING] Wheel template not found: {path}")
            continue
        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, WHEEL_CANNY_LO, WHEEL_CANNY_HI).astype(np.float32)
        templates.append((edges, edges.shape[1], edges.shape[0]))  # (edges, w, h)
        print(f"[WHEEL] Loaded template: {os.path.basename(path)}  {img.shape[1]}x{img.shape[0]}")
    if not templates:
        print("[WARNING] No wheel templates loaded - falling back to colour detection")
    return templates

_WHEEL_TEMPLATES = _load_wheel_templates()


# Full ore sack - orange tile marker #FB6501
# separate_colors.jpg: H 10-15, S mean=253, V mean=251
# OpenCV HSV: H ~12, S ~253, V ~251
SACK_LOWER = np.array([ 8, 200, 200])
SACK_UPPER = np.array([16, 255, 255])
SACK_MIN_PIXELS = 60

# Bank - solid blue tile marker #0000FA
# separate_colors.jpg: H 120-125, S mean=254, V mean=250
# OpenCV HSV: H ~122, S ~254, V ~250
BANK_LOWER = np.array([118, 220, 220])
BANK_UPPER = np.array([127, 255, 255])
BANK_MIN_PIXELS = 60

# ---------------------------------------------------------------------------
# Workflow config
# ---------------------------------------------------------------------------

# Optional fixed-position fallbacks if auto-detection fails.
# Set to (x, y) to override; leave None to rely on colour detection only.
HOPPER_POS_OVERRIDE = None
WHEEL_POS_OVERRIDE  = None
SACK_POS_OVERRIDE   = None
BANK_POS_OVERRIDE   = None

# Seconds to wait after clicking each object for the action to complete
DEPOSIT_WAIT    = 1.5
COLLECTION_WAIT = 1.0
BANK_WAIT       = 2.5   # time to wait for bank interface to open

# ---------------------------------------------------------------------------
# Inventory grid config
# ---------------------------------------------------------------------------
# Set INVENTORY_TOPLEFT to the screen (x, y) of the TOP-LEFT corner of the
# first inventory slot (slot 0 = pickaxe slot). You can find this by hovering
# your mouse over the slot in-game and running:
#   import pyautogui; print(pyautogui.position())
#
# Standard OSRS inventory: 4 cols x 7 rows, ~42x36 px per slot.
INVENTORY_TOPLEFT = (3129, 943)
INVENTORY_SLOT_W  = 63      # pixels per slot (horizontal)
INVENTORY_SLOT_H  = 54      # pixels per slot (vertical)
INVENTORY_COLS    = 4
INVENTORY_ROWS    = 7

# Slot 0 (top-left of the 4x7 grid) is the pickaxe and is always skipped.
# Slots 1-27 are deposited if occupied.

# A slot is considered OCCUPIED if at least SLOT_COLOR_MIN_PX pixels inside it
# have saturation above SLOT_COLOR_S_MIN.
# Empty OSRS slots are near-grey (S ~68). Ores and items have S >> 80.
SLOT_COLOR_S_MIN  = 100  # minimum S to count as a "coloured" pixel
                         # Empty OSRS slots: S peaks at ~88, never above ~100 -> 0 false positives
                         # Ore/item pixels:  S>100 count is 82-823 even for low-colour items
SLOT_COLOR_MIN_PX = 12   # minimum coloured pixels to flag slot as occupied

# Seconds to wait after clicking a broken wheel for the character to walk
# over and complete the fix animation before re-checking for a second wheel.
WHEEL_FIX_WAIT     = 6.0
WHEEL_RECHECK_WAIT = 3.5

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class Circle:
    x: int           # screen x (centre)
    y: int           # screen y (centre)
    radius: int
    green_ratio: float   # fraction of circle that is bright green (0.0 - 1.0)
    yellow_ratio: float = 0.0  # fraction of circle that is yellow (depleted indicator)


# Shared stop flag - set by hotkey or other signals
_stop_event = threading.Event()


# ---------------------------------------------------------------------------
# Hotkey setup
# ---------------------------------------------------------------------------

def setup_hotkey() -> None:
    """Register the F12 (or configured) stop hotkey in a background thread."""
    if not KEYBOARD_AVAILABLE:
        return

    def _on_stop():
        print(f"\n[{STOP_HOTKEY}] Stop hotkey pressed - shutting down...")
        _stop_event.set()

    try:
        keyboard.add_hotkey(STOP_HOTKEY, _on_stop)
        print(f"Hotkey registered: press {STOP_HOTKEY} to stop the bot.")
    except Exception as e:
        print(f"[WARNING] Could not register hotkey ({e}). Run as administrator if on Windows.")


# ---------------------------------------------------------------------------
# Screen capture
# ---------------------------------------------------------------------------

def capture_screen(region=None) -> np.ndarray:
    with mss.mss() as sct:
        if region:
            monitor = {
                "top": region[1],
                "left": region[0],
                "width": region[2],
                "height": region[3],
            }
        else:
            monitor = sct.monitors[1]  # primary monitor
        raw = sct.grab(monitor)
        img = np.array(raw)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


# ---------------------------------------------------------------------------
# Inventory-full dialog detection
# ---------------------------------------------------------------------------

def check_inventory_full_dialog(img: np.ndarray, region_offset=(0, 0)) -> Optional[tuple]:
    """
    Look for the OSRS 'Your inventory is too full' dialog by detecting
    the distinctive blue 'Click here to continue' text.

    Only scans the bottom DIALOG_SCREEN_FRACTION of the screen - OSRS
    dialogs always appear there, and this prevents the bank highlight
    (also blue) from triggering false positives.

    Returns the (screen_x, screen_y) centre of the blue text to click,
    or None if no dialog is found.
    """
    h, w = img.shape[:2]

    # Crop to bottom-left only - where the dialog always appears
    x_end  = int(w * DIALOG_LEFT_FRACTION)
    y_start = int(h * (1.0 - DIALOG_BOTTOM_FRACTION))
    roi = img[y_start:, :x_end]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, DIALOG_BLUE_LOWER, DIALOG_BLUE_UPPER)

    if cv2.countNonZero(blue_mask) < DIALOG_MIN_PIXELS:
        return None

    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest)
    if M["m00"] == 0:
        return None

    cx = int(M["m10"] / M["m00"]) + region_offset[0]
    cy = int(M["m01"] / M["m00"]) + y_start + region_offset[1]
    return (cx, cy)


# ---------------------------------------------------------------------------
# Circle detection
# ---------------------------------------------------------------------------

def _find_circles_by_mask(img: np.ndarray, candidate_mask: np.ndarray,
                           green_mask: np.ndarray, yellow_mask: np.ndarray,
                           region_offset=(0, 0)) -> List[Circle]:
    """
    Internal helper: find circular blobs in candidate_mask and measure their
    green and yellow content. Used by find_all_highlight_circles.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(candidate_mask, cv2.MORPH_OPEN,   kernel)
    cleaned = cv2.morphologyEx(cleaned,        cv2.MORPH_DILATE, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    circles: List[Circle] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 30:
            continue
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter ** 2)
        if circularity < 0.45:
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        cx, cy, radius = int(cx), int(cy), int(radius)
        if not (MIN_RADIUS <= radius <= MAX_RADIUS):
            continue

        circle_mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.circle(circle_mask, (cx, cy), radius, 255, -1)

        total   = cv2.countNonZero(circle_mask)
        g_px    = cv2.countNonZero(cv2.bitwise_and(green_mask,  circle_mask))
        y_px    = cv2.countNonZero(cv2.bitwise_and(yellow_mask, circle_mask))

        green_ratio  = g_px / total if total else 0.0
        yellow_ratio = y_px / total if total else 0.0

        circles.append(Circle(
            cx + region_offset[0],
            cy + region_offset[1],
            radius, green_ratio, yellow_ratio
        ))
    return circles


def find_all_highlight_circles(img: np.ndarray,
                                region_offset=(0, 0)) -> List[Circle]:
    """
    Scans the full image for both green (available) and yellow (depleted)
    highlight circles and returns all of them in a single list.

    This is viewport-movement-safe because it re-detects every circle from
    scratch on every frame rather than remembering fixed screen coordinates.

    Each Circle has:
      green_ratio  >= FULL_GREEN_THRESHOLD  -> available, can be clicked
      yellow_ratio >= YELLOW_DEPLETED_THRESHOLD -> depleted, do not click
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    green_mask  = cv2.inRange(hsv, FULL_GREEN_LOWER, FULL_GREEN_UPPER)
    yellow_mask = cv2.inRange(hsv, YELLOW_LOWER,     YELLOW_UPPER)

    # Find candidates in green and yellow regions separately, then merge
    # (avoids one colour's contours swallowing the other's)
    green_circles  = _find_circles_by_mask(img, green_mask,  green_mask, yellow_mask, region_offset)
    yellow_circles = _find_circles_by_mask(img, yellow_mask, green_mask, yellow_mask, region_offset)

    # Deduplicate: if a green and yellow circle overlap (same rock mid-transition)
    # keep only the one with the higher dominant ratio
    merged: List[Circle] = list(green_circles)
    for yc in yellow_circles:
        duplicate = any(
            abs(yc.x - gc.x) < 15 and abs(yc.y - gc.y) < 15
            for gc in green_circles
        )
        if not duplicate:
            merged.append(yc)

    return merged


def find_circle_near(circles: List[Circle], x: int, y: int,
                     max_dist: int = MAX_TRACKING_DRIFT) -> Optional[Circle]:
    """
    Return the circle closest to (x, y) within max_dist pixels, or None.
    Used to re-locate the current target after viewport movement.
    """
    candidates = [
        c for c in circles
        if ((c.x - x) ** 2 + (c.y - y) ** 2) ** 0.5 <= max_dist
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda c: (c.x - x) ** 2 + (c.y - y) ** 2)


def screen_center() -> tuple:
    """Return the (x, y) centre of the primary monitor."""
    w, h = pyautogui.size()
    return (w // 2, h // 2)


def best_available_circle(circles: List[Circle]) -> Optional[Circle]:
    """
    Return the best available (green) circle closest to the screen centre.
    Excludes circles that are yellow (depleted).

    Scoring: lower is better.
      score = distance_to_center - (green_ratio * 30)
    """
    available = [
        c for c in circles
        if c.green_ratio >= FULL_GREEN_THRESHOLD
        and c.yellow_ratio < YELLOW_DEPLETED_THRESHOLD
    ]
    if not available:
        return None

    cx, cy = screen_center()

    def score(c: Circle) -> float:
        dist = ((c.x - cx) ** 2 + (c.y - cy) ** 2) ** 0.5
        return dist - (c.green_ratio * 30)

    return min(available, key=score)


# ---------------------------------------------------------------------------
# Mouse control
# ---------------------------------------------------------------------------

def human_click(x: int, y: int) -> None:
    """Move to (x, y) with a small random jitter and click."""
    jx = random.randint(-CLICK_JITTER, CLICK_JITTER)
    jy = random.randint(-CLICK_JITTER, CLICK_JITTER)
    duration = random.uniform(MOVE_DURATION_MIN, MOVE_DURATION_MAX)

    pyautogui.moveTo(x + jx, y + jy, duration=duration)
    time.sleep(random.uniform(0.04, 0.12))
    pyautogui.click()
    time.sleep(random.uniform(0.15, 0.35))


# ---------------------------------------------------------------------------
# Workflow helpers
# ---------------------------------------------------------------------------

def find_object_centroid(img: np.ndarray,
                          lower: np.ndarray, upper: np.ndarray,
                          lower2: np.ndarray = None, upper2: np.ndarray = None,
                          min_pixels: int = 50,
                          region_offset: tuple = (0, 0)) -> Optional[tuple]:
    """
    Detect a highlighted game object by HSV colour and return the screen-space
    (x, y) centroid of the largest matching blob, or None if not found.

    Supports two HSV ranges (lower2/upper2) to handle red which wraps at H=0.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)
    if lower2 is not None and upper2 is not None:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower2, upper2))

    if cv2.countNonZero(mask) < min_pixels:
        return None

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest)
    if M["m00"] == 0:
        return None

    cx = int(M["m10"] / M["m00"]) + region_offset[0]
    cy = int(M["m01"] / M["m00"]) + region_offset[1]
    return (cx, cy)


def detect_hopper(img: np.ndarray, region_offset=(0, 0)) -> Optional[tuple]:
    """Find the hopper highlight. Returns screen (x, y) or None."""
    pos = find_object_centroid(img, HOPPER_LOWER, HOPPER_UPPER,
                               min_pixels=HOPPER_MIN_PIXELS,
                               region_offset=region_offset)
    return pos or HOPPER_POS_OVERRIDE


def detect_wheel(img: np.ndarray, region_offset=(0, 0)) -> Optional[tuple]:
    """
    Find the broken water wheel using edge-based template matching.

    Extracts Canny edges from the current frame and slides the pre-computed
    wheel-template edge map across them. This is colour-independent - it
    finds the wheel by shape, not by HSV range - so viewport movement,
    lighting changes, and ground/water textures do not cause false positives.

    Falls back to HSV colour detection if the template image is missing.
    Returns screen (x, y) centre of the best match, or None.
    """
    if not _WHEEL_TEMPLATES:
        # No templates loaded - fall back to colour detection
        pos = find_object_centroid(img, WHEEL_LOWER, WHEEL_UPPER,
                                   min_pixels=WHEEL_MIN_PIXELS,
                                   region_offset=region_offset)
        return pos or WHEEL_POS_OVERRIDE

    gray       = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    frame_edges = cv2.Canny(gray, WHEEL_CANNY_LO, WHEEL_CANNY_HI).astype(np.float32)
    fh, fw     = frame_edges.shape[:2]

    best_val  = -1.0
    best_pos  = None

    for tmpl_edges, tw, th in _WHEEL_TEMPLATES:
        if fh < th or fw < tw:
            continue   # template larger than frame - skip
        result = cv2.matchTemplate(frame_edges, tmpl_edges, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val > best_val:
            best_val = max_val
            best_pos = (max_loc[0] + tw // 2 + region_offset[0],
                        max_loc[1] + th // 2 + region_offset[1])

    if best_val < WHEEL_MATCH_THRESHOLD:
        return WHEEL_POS_OVERRIDE

    print(f"[WHEEL] Template match score {best_val:.3f} at {best_pos}")
    return best_pos


def detect_sack(img: np.ndarray, region_offset=(0, 0)) -> Optional[tuple]:
    """
    Find the orange (#FF6600) full-sack indicator in the bottom-left region.
    Only scans the bottom-left region of the frame (SACK_LEFT_FRACTION x
    SACK_BOTTOM_FRACTION) - that is where the sack indicator appears in-game.
    Returns screen (x, y) or None.
    """
    h, w = img.shape[:2]
    x_end   = int(w * SACK_LEFT_FRACTION)
    y_start = int(h * (1.0 - SACK_BOTTOM_FRACTION))
    roi = img[y_start:, :x_end]

    pos = find_object_centroid(roi,
                               SACK_LOWER, SACK_UPPER,
                               min_pixels=SACK_MIN_PIXELS,
                               region_offset=(region_offset[0],
                                              region_offset[1] + y_start))
    return pos or SACK_POS_OVERRIDE


def detect_bank(img: np.ndarray, region_offset=(0, 0)) -> Optional[tuple]:
    """Find the bank booth highlight. Returns screen (x, y) or None."""
    pos = find_object_centroid(img, BANK_LOWER, BANK_UPPER,
                               min_pixels=BANK_MIN_PIXELS,
                               region_offset=region_offset)
    return pos or BANK_POS_OVERRIDE


def step_deposit_hopper(img: np.ndarray, region_offset=(0, 0)) -> bool:
    """Detect and click the hopper. Returns True if clicked."""
    pos = detect_hopper(img, region_offset)
    if pos is None:
        print("[HOPPER] Not detected on screen - skipping.")
        return False
    print(f"Depositing into hopper at {pos}")
    human_click(*pos)
    time.sleep(DEPOSIT_WAIT)
    return True


def step_fix_wheel(img: np.ndarray, region_offset=(0, 0)) -> bool:
    """
    Fix the water wheel if the broken-wheel template is matched on screen.
    Clicks the wheel then polls until the cyan outline disappears
    (walk + fix animation complete) before returning.
    Falls back to WHEEL_FIX_WAIT seconds if detection is ambiguous.
    Returns True if a wheel was clicked.
    """
    pos = detect_wheel(img, region_offset)
    if pos is None:
        return False
    print(f"Broken wheel detected - clicking to fix at {pos}")
    human_click(*pos)

    # Short initial pause so the character starts walking before we poll
    time.sleep(2.0)

    # Poll until the cyan outline is gone (wheel fixed) or we time out
    deadline = time.time() + WHEEL_FIX_WAIT + 8.0  # generous extra buffer
    while time.time() < deadline:
        check = capture_screen(SCAN_REGION)
        if detect_wheel(check, region_offset) is None:
            print("[WHEEL] Cyan gone - wheel fix confirmed")
            return True
        time.sleep(0.8)

    print("[WHEEL] Timed out waiting for cyan to clear - proceeding anyway")
    return True


def step_collect_sack(img: np.ndarray, region_offset=(0, 0)) -> bool:
    """Collect from the sack if the red highlight is visible. Returns True if clicked."""
    pos = detect_sack(img, region_offset)
    if pos is None:
        return False
    print(f"Collecting ore from sack at {pos}")
    human_click(*pos)
    time.sleep(COLLECTION_WAIT)
    return True


def get_slot_center(slot_idx: int) -> Optional[tuple]:
    """
    Return the screen (x, y) centre of the given inventory slot index (0-27).
    Returns None if INVENTORY_TOPLEFT is not configured.
    """
    if INVENTORY_TOPLEFT is None:
        return None
    col = slot_idx % INVENTORY_COLS
    row = slot_idx // INVENTORY_COLS
    x = INVENTORY_TOPLEFT[0] + col * INVENTORY_SLOT_W + INVENTORY_SLOT_W // 2
    y = INVENTORY_TOPLEFT[1] + row * INVENTORY_SLOT_H + INVENTORY_SLOT_H // 2
    return (x, y)


def slot_is_occupied(slot_idx: int) -> bool:
    """
    Capture the inventory slot and check if it contains an item.

    Uses saturation rather than brightness: empty OSRS slots are near-grey
    (S ~68) while ores/items have clearly saturated pixels (S > 80).
    Returns False if INVENTORY_TOPLEFT is not configured.
    """
    pos = get_slot_center(slot_idx)
    if pos is None:
        return False

    x, y = pos
    hw = INVENTORY_SLOT_W // 2 - 3
    hh = INVENTORY_SLOT_H // 2 - 3

    with mss.mss() as sct:
        region = {"top": y - hh, "left": x - hw, "width": hw * 2, "height": hh * 2}
        raw = sct.grab(region)
        slot_img = np.array(raw)

    bgr = cv2.cvtColor(slot_img, cv2.COLOR_BGRA2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    coloured_pixels = int((hsv[:, :, 1] > SLOT_COLOR_S_MIN).sum())
    return coloured_pixels >= SLOT_COLOR_MIN_PX


def inventory_is_empty() -> bool:
    """
    Return True when all inventory slots 1-27 contain no item.
    Slot 0 (pickaxe) is always ignored.
    Returns True if INVENTORY_TOPLEFT is not configured (assume empty).
    Prints the first occupied slot found to help diagnose false positives.
    """
    if INVENTORY_TOPLEFT is None:
        return True
    for idx in range(1, INVENTORY_COLS * INVENTORY_ROWS):
        if slot_is_occupied(idx):
            pos = get_slot_center(idx)
            print(f"[INV] Slot {idx} occupied at {pos} (S>{SLOT_COLOR_S_MIN} px >= {SLOT_COLOR_MIN_PX})")
            return False
    return True


def inventory_is_full() -> bool:
    """
    Return True when every inventory slot 1-27 contains an item.
    Slot 0 (pickaxe) is always ignored.
    Returns False if INVENTORY_TOPLEFT is not configured.
    """
    if INVENTORY_TOPLEFT is None:
        return False
    for idx in range(1, INVENTORY_COLS * INVENTORY_ROWS):
        if not slot_is_occupied(idx):
            return False
    return True


def deposit_inventory_items() -> int:
    """
    Click each occupied inventory slot to deposit its item.

    Slot 0 (top-left) is always skipped - that is the pickaxe.
    Slots 1-27 are clicked if they contain an item (colour-detected).
    Returns the number of slots clicked.
    Requires INVENTORY_TOPLEFT to be set; returns 0 otherwise.
    """
    if INVENTORY_TOPLEFT is None:
        return 0

    clicked = 0
    total_slots = INVENTORY_COLS * INVENTORY_ROWS   # 28

    for idx in range(1, total_slots):   # start at 1 - slot 0 is always the pickaxe
        if slot_is_occupied(idx):
            pos = get_slot_center(idx)
            if pos:
                human_click(*pos)
                time.sleep(random.uniform(0.10, 0.22))
                clicked += 1

    return clicked


def step_bank(img: np.ndarray, region_offset=(0, 0)) -> bool:
    """
    1. Detect the blue bank booth and click it.
    2. Wait for the bank interface to open.
    3. Click each occupied inventory slot (skipping the pickaxe) to deposit.
    4. Repeat until no more occupied slots are found (inventory = empty_bank state).
    5. Close the bank.
    Returns True if the bank booth was found and clicked.
    """
    pos = detect_bank(img, region_offset)
    if pos is None:
        print("[BANK] Not detected on screen - skipping.")
        return False

    print(f"Opening bank at {pos}")
    human_click(*pos)
    time.sleep(BANK_WAIT)  # wait for bank interface to open

    if INVENTORY_TOPLEFT is not None:
        # Click items one by one until inventory is clear
        pass_num = 0
        while True:
            pass_num += 1
            clicked = deposit_inventory_items()
            print(f"  Bank pass {pass_num}: deposited {clicked} item(s)")
            if clicked == 0:
                break  # inventory matches empty_bank state
            time.sleep(0.4)
    else:
        # Inventory position not configured - fall back to deposit-all shortcut
        print("  [BANK] INVENTORY_TOPLEFT not set - using deposit-all shortcut.")
        print("  Set INVENTORY_TOPLEFT in the config to enable per-item deposit.")
        pyautogui.press("space")
        time.sleep(0.6)

    pyautogui.press("escape")  # close bank interface
    time.sleep(0.3)
    return True


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

class BotState:
    MINING   = "MINING"
    HOPPER   = "HOPPER"
    WHEEL    = "WHEEL"
    SACK     = "SACK"
    BANKING  = "BANKING"


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 50)
    print("  OSRS Motherlode Mine Bot")
    print("=" * 50)
    print(f"Stop: press {STOP_HOTKEY}  |  move mouse to top-left  |  Ctrl+C\n")

    if HOPPER_POS_OVERRIDE is None:
        print("[INFO] HOPPER_POS_OVERRIDE not set - hopper will be auto-detected by colour.")
    if BANK_POS_OVERRIDE is None:
        print("[INFO] BANK_POS_OVERRIDE not set - bank will be auto-detected by colour.\n")

    setup_hotkey()

    print("Starting in 3 seconds - switch to the game now...")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1)

    print("Bot running.\n")
    print(f"Initial state: {BotState.MINING}\n")

    state: str = BotState.MINING
    current_target: Optional[Circle] = None
    last_click_time: float = 0.0
    last_dialog_time: float = 0.0
    region_offset = (SCAN_REGION[0], SCAN_REGION[1]) if SCAN_REGION else (0, 0)

    while not _stop_event.is_set():
        try:
            img = capture_screen(SCAN_REGION)

            # --- Inventory-full dialog (only appears while mining) ---
            # Restrict to MINING state so a stale/false dialog does not
            # interrupt hopper deposit, wheel fix, sack collection, or banking.
            now_t = time.time()
            if state == BotState.MINING and now_t - last_dialog_time > DIALOG_COOLDOWN:
                dialog_pos = check_inventory_full_dialog(img, region_offset)
                if dialog_pos:
                    print("Inventory full dialog - dismissing and moving to hopper")
                    human_click(*dialog_pos)
                    last_dialog_time = now_t
                    time.sleep(0.5)
                    state = BotState.HOPPER
                    current_target = None
                    continue

            # -------------------------------------------------------
            # STATE: HOPPER - deposit pay-dirt into hopper
            # -------------------------------------------------------
            if state == BotState.HOPPER:
                step_deposit_hopper(img, region_offset)
                # Wait until the inventory is confirmed empty before moving on.
                # This prevents advancing to WHEEL while the deposit animation
                # is still in progress and the inventory still shows items.
                print("[HOPPER] Waiting for inventory to empty...")
                empty_deadline = time.time() + 20.0
                while time.time() < empty_deadline and not _stop_event.is_set():
                    if inventory_is_empty():
                        print("[HOPPER] Inventory empty - moving to wheel check")
                        break
                    time.sleep(0.8)
                else:
                    print("[HOPPER] Timed out waiting for empty inventory - proceeding anyway")
                state = BotState.WHEEL
                continue

            # -------------------------------------------------------
            # STATE: WHEEL - fix all broken wheels (cyan outline)
            # -------------------------------------------------------
            if state == BotState.WHEEL:
                # Keep fixing wheels until no cyan outline is visible.
                # Safety cap prevents an infinite loop if detection glitches.
                MAX_WHEEL_FIXES = 2  # there are at most 2 wheels in Motherlode Mine
                fixed_count = 0
                while fixed_count < MAX_WHEEL_FIXES and not _stop_event.is_set():
                    img_check = capture_screen(SCAN_REGION)
                    if detect_wheel(img_check, region_offset) is None:
                        # No broken wheel visible - all fixed (or none were broken)
                        break
                    fixed = step_fix_wheel(img_check, region_offset)
                    if fixed:
                        fixed_count += 1
                        print(f"Wheel {fixed_count} fixed - rechecking for more broken wheels...")
                        time.sleep(WHEEL_RECHECK_WAIT)
                    else:
                        # detect_wheel found something but step_fix_wheel didn't click
                        # (shouldn't happen, but guards against an edge case loop)
                        break
                if fixed_count:
                    print(f"Fixed {fixed_count} wheel(s) - moving to sack")
                else:
                    print("[WHEEL] No broken wheels detected - moving to sack")
                state = BotState.SACK
                continue

            # -------------------------------------------------------
            # STATE: SACK - collect cleaned ore from sack
            # Only reached after HOPPER and WHEEL - no upfront visibility
            # gate needed, just click the sack and wait for inventory to fill.
            # -------------------------------------------------------
            if state == BotState.SACK:
                img_fresh = capture_screen(SCAN_REGION)
                collected = step_collect_sack(img_fresh, region_offset)
                if collected:
                    print("[SACK] Waiting for inventory to fill...")
                    full_deadline = time.time() + 20.0
                    while time.time() < full_deadline and not _stop_event.is_set():
                        if inventory_is_full():
                            print("[SACK] Inventory full - moving to bank")
                            break
                        time.sleep(0.8)
                    else:
                        print("[SACK] Timed out waiting for full inventory - proceeding to bank anyway")
                    state = BotState.BANKING
                else:
                    print("[SACK] Sack not detected - returning to mine")
                    state = BotState.MINING
                continue

            # -------------------------------------------------------
            # STATE: BANKING - click bank, deposit items, walk back to mine
            # -------------------------------------------------------
            if state == BotState.BANKING:
                img_fresh = capture_screen(SCAN_REGION)
                banked = step_bank(img_fresh, region_offset)
                if banked:
                    print("Banked - walking back to mine area")
                else:
                    print("Bank not detected - walking back to mine area anyway")
                # Walk back toward the mine entrance before resuming mining
                human_click(2262, 1111)
                print("Walking to mine - waiting 4 seconds...")
                time.sleep(4.0)
                state = BotState.MINING
                continue

            # -------------------------------------------------------
            # STATE: MINING - find and click green ore veins
            # -------------------------------------------------------
            circles = find_all_highlight_circles(img, region_offset)
            best    = best_available_circle(circles)
            now     = time.time()
            need_click = False

            if best is None and not circles:
                # Nothing visible at all - just wait
                time.sleep(SCAN_INTERVAL)
                continue

            if best is None:
                # Only yellow/depleted circles visible
                if current_target is not None:
                    print("All visible veins depleted - waiting for respawn...")
                    current_target = None
                time.sleep(SCAN_INTERVAL)
                continue

            if current_target is None:
                # No active target - click the best one
                need_click = True
                print(f"Targeting vein at ({best.x},{best.y})  green={best.green_ratio:.2f}")

            else:
                # Re-locate current target in this frame (handles viewport movement)
                target_now = find_circle_near(circles, current_target.x, current_target.y)

                if target_now is None:
                    # Target drifted off detection range - re-find
                    need_click = True
                    print(f"Target lost (viewport moved?) - re-targeting ({best.x},{best.y})")

                elif target_now.yellow_ratio >= YELLOW_DEPLETED_THRESHOLD:
                    # Target turned yellow - depleted
                    need_click = True
                    print(
                        f"Vein depleted at ({target_now.x},{target_now.y}) - "
                        f"switching to ({best.x},{best.y})"
                    )

                else:
                    # Still green - update stored position to follow viewport
                    current_target = target_now
                    if now - last_click_time > RECLICK_AFTER:
                        need_click = True
                        print(f"Re-clicking vein at ({current_target.x},{current_target.y})")

            if need_click:
                human_click(best.x, best.y)
                current_target = best
                last_click_time = now

            time.sleep(SCAN_INTERVAL)

        except pyautogui.FailSafeException:
            print("\nFailsafe triggered - bot stopped.")
            break
        except KeyboardInterrupt:
            print("\nKeyboardInterrupt - bot stopped.")
            break
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(1)

    print("Bot has exited cleanly.")
    if KEYBOARD_AVAILABLE:
        keyboard.unhook_all()


if __name__ == "__main__":
    main()
