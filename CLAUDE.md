# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A computer-vision automation bot for Old School RuneScape's **Motherlode Mine**. It screen-captures the live game, detects highlighted objects, and drives the real mouse to run the full loop:

`MINE green ore veins → deposit pay-dirt in HOPPER → fix broken water WHEEL → collect ore from SACK → BANK → repeat`

There are **two interchangeable detection backends** behind one shared workflow (see Architecture).

## Commands

```bash
pip install -r requirements.txt   # core deps (pyautogui, opencv, numpy, mss, keyboard)
pip install ultralytics           # REQUIRED for any YOLO script; NOT in requirements.txt

python osrs_bot.py        # run the bot, HSV color-detection backend
python yolo_bot.py        # run the bot, YOLOv11 backend (needs best.pt) + HSV fallback

# Dev / calibration loop (no test suite exists — these are how you verify changes):
python calibrate.py       # screenshot + draw detected ore circles -> calibration_output.png
python test_yolo.py       # live window of YOLO detections with per-class hit/miss + conf slider
python debug_inventory.py # overlay the inventory slot grid -> debug_slots_annotated.png / .txt
python color_picker.py    # print HSV/hex under the cursor (for tuning marker colors)

# ML pipeline:
python collect_data.py    # SPACE captures a frame to training_data/raw*/ ; F12 stops
python train_yolo.py      # train -> runs/detect/osrs_bot/weights/best.pt
```

Stop a running bot: **F12**, move the mouse to the **top-left corner** (pyautogui failsafe), or **Ctrl+C**.

## Architecture

**`osrs_bot.py` is canonical and self-contained.** It holds every config constant, the state machine, mouse control (`human_click`), inventory logic, and the HSV detection functions.

**`yolo_bot.py` is a thin detection-swap layer.** It `import`s nearly everything from `osrs_bot` (config, helpers, `BotState`, the stop event) and overrides only the `detect_*` functions to use the YOLOv11 model. When YOLO finds nothing, it falls back to `osrs_bot`'s HSV detection.

> Consequence: change shared config or workflow **only in `osrs_bot.py`** — it propagates to both bots. Editing constants in `yolo_bot.py` will not work; it imports them. (A few constants are also duplicated into `calibrate.py` and `debug_inventory.py` by hand — keep those in sync manually.)

**State machine** (`main()` in each file): `MINING → HOPPER → WHEEL → SACK → BANKING → MINING`. The design re-detects everything from scratch every frame and tracks **no fixed world coordinates**, so it tolerates viewport drift. The inventory-full dialog is the trigger that breaks out of `MINING`.

**Detection subsystems (HSV path in `osrs_bot.py`):**
- *Ore veins* — green = available, yellow = depleted; HSV masks + circularity contour filtering (`find_all_highlight_circles`). Green/yellow ratios decide click vs. switch.
- *Tile-marker objects* (hopper, sack, bank) — solid RuneLite marker colors, centroid of largest blob (`find_object_centroid`).
- *Broken wheel* — **edge-based template matching** against `ref_images/broken_wheel_outline.jpg` (color-independent), with HSV fallback (`detect_wheel`).
- *Inventory* — per-slot **saturation** sampling over a fixed 4×7 grid; slot 0 is the pickaxe and is always skipped.
- *Inventory-full dialog* — blue "Click here to continue" text inside a bottom-left ROI.

**YOLO path (`yolo_bot.py`):** loads `best.pt` and detects 12 classes (`node_full`/`node_empty`, `inventory_empty`/`full`/`not_full`, `hopper`, `broken_wheel`, `sack_full`/`empty`, `bank`/`bank_empty`/`bank_not_empty`). Node and inventory classes replace the HSV circle + slot-saturation logic; other objects fall back to HSV when no detection clears confidence.

## ML training pipeline

1. `collect_data.py` saves frames to `training_data/raw*/` (if `best.pt` exists it also prints what the current model detects, so you know what's still missing).
2. Label + augment on **Roboflow** (workspace/project in `data.yaml`), export **"YOLOv8 PyTorch"** format, unzip into the repo root → produces `data.yaml`, `train/`, `valid/`, `test/`.
3. `train_yolo.py` trains and writes `runs/detect/osrs_bot/weights/best.pt`. It **resumes from the repo-root `best.pt` if present** (incremental top-up training), otherwise starts from the base `yolo11n.pt`. Defaults to GPU `device=0` (set to `"cpu"` if no NVIDIA GPU).
4. **Copy `runs/detect/osrs_bot/weights/best.pt` to the repo-root `best.pt`** — that root file is what both `yolo_bot.py` and `test_yolo.py` load. This manual copy is easy to forget; the root model can lag the latest training run.

## Machine-specific calibration (read before touching detection)

The "magic numbers" are deliberately calibrated, not arbitrary — inline comments record the source hex colors and sample HSV ranges.

- **All screen coordinates are hardcoded for one specific high-resolution display** and must be re-tuned on any other machine: `INVENTORY_TOPLEFT`, `INVENTORY_SLOT_W/H`, `GAME_MAX_Y`, and the hardcoded bank walk-back click `human_click(2262, 1111)` in both `main()` loops. Find slot coords with `pyautogui.position()`; verify the grid with `debug_inventory.py`.
- **HSV ranges target specific RuneLite tile-marker colors.** If markers or display change, re-sample with `color_picker.py` and confirm with `calibrate.py` / `test_yolo.py`.
- The bot drives the real mouse and screen — run it on the machine where the game is actually displayed (the repo lives under a Windows path mounted in WSL), not headless.
- `data.yaml` declares 13 classes including `player`, but bot logic uses only the 12 above; `player` is labeled in the dataset but unused.
