"""
debug_inventory.py - visualise inventory slot detection

Run this while the game is open (in the MINING state with a full inventory,
OR right after depositing with an empty inventory).

It saves two files:
  debug_slots_annotated.png  - screenshot with slot boxes drawn over it
  debug_slots_stats.txt      - per-slot saturation numbers

The annotated image lets you verify the slot grid is aligned correctly
with the actual inventory. If the boxes are misaligned, adjust
INVENTORY_TOPLEFT, INVENTORY_SLOT_W, and INVENTORY_SLOT_H in osrs_bot.py.
"""

import cv2
import numpy as np
import mss
import time

# ---- Copy these from osrs_bot.py ----
INVENTORY_TOPLEFT = (3129, 943)
INVENTORY_SLOT_W  = 63
INVENTORY_SLOT_H  = 54
INVENTORY_COLS    = 4
INVENTORY_ROWS    = 7
SLOT_COLOR_S_MIN  = 100
SLOT_COLOR_MIN_PX = 12
# -------------------------------------

print("Taking screenshot in 2 seconds - switch to the game now...")
time.sleep(2)

with mss.mss() as sct:
    monitor = sct.monitors[1]
    raw = sct.grab(monitor)
    full = np.array(raw)
    full = cv2.cvtColor(full, cv2.COLOR_BGRA2BGR)

annotated = full.copy()
lines = ["slot, cx, cy,  S>80, S>100, S>120, mean_S, occupied"]

for slot_idx in range(INVENTORY_COLS * INVENTORY_ROWS):
    col = slot_idx % INVENTORY_COLS
    row = slot_idx // INVENTORY_COLS
    cx = INVENTORY_TOPLEFT[0] + col * INVENTORY_SLOT_W + INVENTORY_SLOT_W // 2
    cy = INVENTORY_TOPLEFT[1] + row * INVENTORY_SLOT_H + INVENTORY_SLOT_H // 2
    hw = INVENTORY_SLOT_W  // 2 - 3
    hh = INVENTORY_SLOT_H // 2 - 3
    x1, y1 = cx - hw, cy - hh
    x2, y2 = cx + hw, cy + hh

    # Sample the region
    region_bgr = full[y1:y2, x1:x2]
    if region_bgr.size == 0:
        lines.append(f"{slot_idx:>4},  OUT OF BOUNDS")
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 1)
        continue

    hsv   = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2HSV)
    s     = hsv[:, :, 1]
    px80  = int((s > 80).sum())
    px100 = int((s > 100).sum())
    px120 = int((s > 120).sum())
    mean_s = float(s.mean())
    occupied = px100 >= SLOT_COLOR_MIN_PX

    label = "OCC" if occupied else "emp"
    color = (0, 255, 0) if occupied else (200, 200, 200)
    if slot_idx == 0:
        color = (255, 165, 0)   # orange = pickaxe slot (always skipped)
        label = "PKX"

    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1)
    cv2.putText(annotated, str(slot_idx), (x1 + 1, y1 + 9),
                cv2.FONT_HERSHEY_PLAIN, 0.6, color, 1)

    lines.append(f"{slot_idx:>4}, {cx:>5}, {cy:>5}, {px80:>5}, {px100:>6}, {px120:>6}, {mean_s:>7.1f}, {label}")

out_img = "debug_slots_annotated.png"
out_txt = "debug_slots_stats.txt"
cv2.imwrite(out_img, annotated)
with open(out_txt, "w") as f:
    f.write("\n".join(lines))

print(f"Saved: {out_img}")
print(f"Saved: {out_txt}")
print()
print("\n".join(lines))
