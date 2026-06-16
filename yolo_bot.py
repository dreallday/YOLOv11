"""
yolo_bot.py - OSRS Motherlode Mine bot using YOLOv11 for object detection

Identical workflow to osrs_bot.py but uses a trained YOLOv11 model (best.pt)
for detecting game objects instead of HSV colour.

Classes detected by the model:
  bank               - bank chest/booth tile marker
  bank_empty         - bank open, nothing deposited yet (unused in logic, kept for future)
  bank_not_empty     - bank open with items inside
  broken_wheel       - water wheel tile marker (needs fixing)
  hopper             - hopper tile marker
  inventory_empty    - all inventory slots empty
  inventory_full     - all inventory slots occupied
  inventory_not_full - inventory partially filled
  node_empty         - depleted ore vein tile marker
  node_full          - available ore vein tile marker
  sack_empty         - sack with no ore ready
  sack_full          - sack with ore ready to collect

Node detection (node_full / node_empty) replaces the HSV circle approach.
Inventory states replace the saturation-based slot checks from osrs_bot.py.

SETUP:
  1. Collect training data:   python collect_data.py
  2. Label on Roboflow and export YOLOv8 PyTorch format
  3. Train:                   python train_yolo.py
  4. Copy best.pt here and run: python yolo_bot.py

pip install ultralytics
"""

# ---------------------------------------------------------------------------
# Shared helpers from osrs_bot
# ---------------------------------------------------------------------------
from osrs_bot import (
    # config
    SCAN_REGION, GAME_MAX_Y,
    STOP_HOTKEY, SCAN_INTERVAL, RECLICK_AFTER,
    FULL_GREEN_THRESHOLD, YELLOW_DEPLETED_THRESHOLD, MAX_TRACKING_DRIFT,
    DEPOSIT_WAIT, COLLECTION_WAIT, BANK_WAIT,
    INVENTORY_TOPLEFT, INVENTORY_SLOT_W, INVENTORY_SLOT_H,
    INVENTORY_COLS, INVENTORY_ROWS,
    WHEEL_FIX_WAIT, WHEEL_RECHECK_WAIT,
    DIALOG_COOLDOWN, DIALOG_LEFT_FRACTION, DIALOG_BOTTOM_FRACTION,
    SACK_LEFT_FRACTION, SACK_BOTTOM_FRACTION,
    HOPPER_POS_OVERRIDE, WHEEL_POS_OVERRIDE, SACK_POS_OVERRIDE, BANK_POS_OVERRIDE,
    # detection helpers
    capture_screen, human_click, screen_center,
    find_all_highlight_circles, find_circle_near, best_available_circle,
    check_inventory_full_dialog,
    slot_is_occupied, inventory_is_empty, inventory_is_full,
    deposit_inventory_items, get_slot_center,
    step_deposit_hopper, step_collect_sack, step_fix_wheel, step_bank,
    BotState, Circle,
    _stop_event, setup_hotkey,
    KEYBOARD_AVAILABLE,
)

import cv2
import numpy as np
import pyautogui
import time
import os
from typing import Optional

try:
    import keyboard
except ImportError:
    pass

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[ERROR] ultralytics not installed. Run:  pip install ultralytics")
    exit(1)

# ---------------------------------------------------------------------------
# YOLO config
# ---------------------------------------------------------------------------
YOLO_MODEL_PATH = os.path.join(os.path.dirname(__file__), "best.pt")
YOLO_CONF       = 0.50

YOLO_CLASSES = {
    "bank":               "bank",
    "bank_empty":         "bank_empty",
    "bank_not_empty":     "bank_not_empty",
    "broken_wheel":       "broken_wheel",
    "hopper":             "hopper",
    "inventory_empty":    "inventory_empty",
    "inventory_full":     "inventory_full",
    "inventory_not_full": "inventory_not_full",
    "node_empty":         "node_empty",
    "node_full":          "node_full",
    "sack_empty":         "sack_empty",
    "sack_full":          "sack_full",
}

if not os.path.exists(YOLO_MODEL_PATH):
    print(f"[ERROR] Model not found: {YOLO_MODEL_PATH}")
    print("Train first with train_yolo.py, then copy best.pt here.")
    exit(1)

model = YOLO(YOLO_MODEL_PATH)
print(f"[YOLO] Model loaded: {YOLO_MODEL_PATH}")

# ---------------------------------------------------------------------------
# YOLO detection helpers
# ---------------------------------------------------------------------------

def detect_with_yolo(img: np.ndarray, class_name: str,
                     region_offset=(0, 0)) -> Optional[tuple]:
    """Return (x, y) centre of best YOLO detection for class_name, or None."""
    results   = model(img, verbose=False, conf=YOLO_CONF)[0]
    best_conf = -1.0
    best_pos  = None
    for box in results.boxes:
        label = results.names[int(box.cls)]
        if label != class_name:
            continue
        conf = float(box.conf)
        if conf > best_conf:
            best_conf = conf
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = int((x1 + x2) / 2) + region_offset[0]
            cy = int((y1 + y2) / 2) + region_offset[1]
            best_pos = (cx, cy)
    if best_pos:
        print(f"[YOLO] {class_name} conf={best_conf:.2f} at {best_pos}")
    return best_pos


def detect_hopper(img, region_offset=(0, 0)):
    return detect_with_yolo(img, "hopper", region_offset) or HOPPER_POS_OVERRIDE

def detect_wheel(img, region_offset=(0, 0)):
    return detect_with_yolo(img, "broken_wheel", region_offset) or WHEEL_POS_OVERRIDE

def detect_sack_full(img, region_offset=(0, 0)):
    """Sack has ore ready to collect."""
    return detect_with_yolo(img, "sack_full", region_offset) or SACK_POS_OVERRIDE

def detect_sack_empty(img, region_offset=(0, 0)):
    """Sack is empty - nothing to collect."""
    return detect_with_yolo(img, "sack_empty", region_offset)

def detect_bank(img, region_offset=(0, 0)):
    return detect_with_yolo(img, "bank", region_offset) or BANK_POS_OVERRIDE

# --- Inventory state helpers (YOLO replaces HSV slot scanning) ---

def yolo_inventory_empty(img, region_offset=(0, 0)) -> bool:
    """True if model detects inventory_empty. Falls back to HSV check."""
    pos = detect_with_yolo(img, "inventory_empty", region_offset)
    if pos is not None:
        return True
    pos_full = detect_with_yolo(img, "inventory_full", region_offset)
    pos_part = detect_with_yolo(img, "inventory_not_full", region_offset)
    if pos_full is not None or pos_part is not None:
        return False
    # No inventory class detected - fall back to HSV
    return inventory_is_empty()

def yolo_inventory_full(img, region_offset=(0, 0)) -> bool:
    """True if model detects inventory_full. Falls back to HSV check."""
    pos = detect_with_yolo(img, "inventory_full", region_offset)
    if pos is not None:
        return True
    pos_empty = detect_with_yolo(img, "inventory_empty", region_offset)
    pos_part  = detect_with_yolo(img, "inventory_not_full", region_offset)
    if pos_empty is not None or pos_part is not None:
        return False
    # No inventory class detected - fall back to HSV
    return inventory_is_full()

# --- Node helpers (replaces green/yellow circle colour detection) ---

def detect_node_full(img, region_offset=(0, 0)):
    """Return position of an available ore vein, or None."""
    return detect_with_yolo(img, "node_full", region_offset)

def detect_node_empty(img, region_offset=(0, 0)):
    """Return position of a depleted ore vein, or None."""
    return detect_with_yolo(img, "node_empty", region_offset)


# ---------------------------------------------------------------------------
# Override step functions to use YOLO detectors
# ---------------------------------------------------------------------------

def step_deposit_hopper_yolo(img, region_offset=(0, 0)):
    pos = detect_hopper(img, region_offset)
    if pos is None:
        print("[HOPPER] Not detected - skipping.")
        return False
    print(f"Depositing into hopper at {pos}")
    human_click(*pos)
    time.sleep(DEPOSIT_WAIT)
    return True


def step_fix_wheel_yolo(img, region_offset=(0, 0)):
    pos = detect_wheel(img, region_offset)
    if pos is None:
        return False
    print(f"Broken wheel detected - clicking to fix at {pos}")
    human_click(*pos)
    time.sleep(2.0)
    deadline = time.time() + WHEEL_FIX_WAIT + 8.0
    while time.time() < deadline:
        check = capture_screen(SCAN_REGION)
        if detect_wheel(check, region_offset) is None:
            print("[WHEEL] Wheel fix confirmed")
            return True
        time.sleep(0.8)
    print("[WHEEL] Timed out waiting for fix")
    return True


def step_collect_sack_yolo(img, region_offset=(0, 0)):
    pos = detect_sack_full(img, region_offset)
    if pos is None:
        return False
    print(f"Collecting ore from sack at {pos}")
    human_click(*pos)
    time.sleep(COLLECTION_WAIT)
    return True


def step_bank_yolo(img, region_offset=(0, 0)):
    pos = detect_bank(img, region_offset)
    if pos is None:
        print("[BANK] Not detected - skipping.")
        return False
    print(f"Opening bank at {pos}")
    human_click(*pos)
    time.sleep(BANK_WAIT)
    if INVENTORY_TOPLEFT is not None:
        pass_num = 0
        while True:
            pass_num += 1
            clicked = deposit_inventory_items()
            print(f"  Bank pass {pass_num}: deposited {clicked} item(s)")
            if clicked == 0:
                break
            time.sleep(0.4)
    import pyautogui as _pag
    _pag.press("escape")
    time.sleep(0.3)
    return True


# ---------------------------------------------------------------------------
# Main loop (same state machine as osrs_bot.py)
# ---------------------------------------------------------------------------

def main():
    print("=" * 50)
    print("  OSRS Motherlode Mine Bot  [YOLO mode]")
    print("=" * 50)
    print(f"Stop: press {STOP_HOTKEY}  |  move mouse to top-left  |  Ctrl+C\n")
    setup_hotkey()

    print("Starting in 3 seconds...")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1)

    state          = BotState.MINING
    current_target = None
    last_click_time  = 0.0
    last_dialog_time = 0.0
    region_offset    = (SCAN_REGION[0], SCAN_REGION[1]) if SCAN_REGION else (0, 0)

    while not _stop_event.is_set():
        try:
            img = capture_screen(SCAN_REGION)

            # Dialog check (MINING only)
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

            if state == BotState.HOPPER:
                step_deposit_hopper_yolo(img, region_offset)
                print("[HOPPER] Waiting for inventory to empty...")
                deadline = time.time() + 20.0
                while time.time() < deadline and not _stop_event.is_set():
                    chk = capture_screen(SCAN_REGION)
                    if yolo_inventory_empty(chk, region_offset):
                        print("[HOPPER] Inventory empty - moving to wheel check")
                        break
                    time.sleep(0.8)
                else:
                    print("[HOPPER] Timed out - proceeding anyway")
                state = BotState.WHEEL
                continue

            if state == BotState.WHEEL:
                fixed_count = 0
                while fixed_count < 2 and not _stop_event.is_set():
                    img_check = capture_screen(SCAN_REGION)
                    if detect_wheel(img_check, region_offset) is None:
                        break
                    fixed = step_fix_wheel_yolo(img_check, region_offset)
                    if fixed:
                        fixed_count += 1
                        print(f"Wheel {fixed_count} fixed - rechecking...")
                        time.sleep(WHEEL_RECHECK_WAIT)
                    else:
                        break
                if fixed_count:
                    print(f"Fixed {fixed_count} wheel(s) - moving to sack")
                else:
                    print("[WHEEL] No broken wheels - moving to sack")
                state = BotState.SACK
                continue

            if state == BotState.SACK:
                img_fresh    = capture_screen(SCAN_REGION)
                sack_visible = detect_sack_full(img_fresh, region_offset) is not None
                if not sack_visible:
                    print("[SACK] Sack not full - returning to mine")
                    state = BotState.MINING
                    continue
                collected = step_collect_sack_yolo(img_fresh, region_offset)
                if collected:
                    print("[SACK] Waiting for inventory to fill...")
                    deadline = time.time() + 20.0
                    while time.time() < deadline and not _stop_event.is_set():
                        chk = capture_screen(SCAN_REGION)
                        if yolo_inventory_full(chk, region_offset):
                            print("[SACK] Inventory full - moving to bank")
                            break
                        time.sleep(0.8)
                    else:
                        print("[SACK] Timed out - proceeding to bank anyway")
                    state = BotState.BANKING
                else:
                    state = BotState.MINING
                continue

            if state == BotState.BANKING:
                img_fresh = capture_screen(SCAN_REGION)
                banked = step_bank_yolo(img_fresh, region_offset)
                print("Banked - walking back to mine area" if banked else "Bank not found - walking back anyway")
                human_click(2262, 1111)
                print("Walking to mine - waiting 4 seconds...")
                time.sleep(4.0)
                state = BotState.MINING
                continue

            # MINING - try YOLO node detection first, fall back to HSV circles
            now = time.time()
            need_click = False

            node_pos = detect_node_full(img, region_offset)
            if node_pos is not None:
                # YOLO found a full node
                tx, ty = node_pos
                if current_target is None:
                    need_click = True
                    print(f"[YOLO] Targeting node_full at ({tx},{ty})")
                elif abs(tx - current_target.x) > MAX_TRACKING_DRIFT or \
                     abs(ty - current_target.y) > MAX_TRACKING_DRIFT:
                    need_click = True
                    print(f"[YOLO] Node moved - re-targeting ({tx},{ty})")
                else:
                    if now - last_click_time > RECLICK_AFTER:
                        need_click = True
                        print(f"[YOLO] Re-clicking node at ({tx},{ty})")

                if need_click:
                    human_click(tx, ty)
                    # Store as a minimal Circle-like object for drift tracking
                    current_target = type("C", (), {"x": tx, "y": ty,
                                                    "green_ratio": 1.0,
                                                    "yellow_ratio": 0.0})()
                    last_click_time = now
                time.sleep(SCAN_INTERVAL)
                continue

            # YOLO found no node_full - check if all nodes are empty
            node_empty_pos = detect_node_empty(img, region_offset)
            if node_empty_pos is not None:
                if current_target is not None:
                    print("[YOLO] All visible nodes depleted - waiting...")
                    current_target = None
                time.sleep(SCAN_INTERVAL)
                continue

            # YOLO found nothing at all - fall back to HSV circle detection
            circles = find_all_highlight_circles(img, region_offset)
            best    = best_available_circle(circles)

            if best is None and not circles:
                time.sleep(SCAN_INTERVAL)
                continue
            if best is None:
                if current_target is not None:
                    print("All visible veins depleted - waiting...")
                    current_target = None
                time.sleep(SCAN_INTERVAL)
                continue

            if current_target is None:
                need_click = True
                print(f"Targeting vein at ({best.x},{best.y})  green={best.green_ratio:.2f}")
            else:
                target_now = find_circle_near(circles, current_target.x, current_target.y)
                if target_now is None:
                    need_click = True
                    print(f"Target lost - re-targeting ({best.x},{best.y})")
                elif target_now.yellow_ratio >= YELLOW_DEPLETED_THRESHOLD:
                    need_click = True
                    print(f"Vein depleted - switching to ({best.x},{best.y})")
                else:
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
