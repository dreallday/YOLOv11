# OSRS Motherlode Mine Bot

A computer-vision automation bot for Old School RuneScape's **Motherlode Mine**. It captures the live game screen, detects highlighted objects, and drives the mouse to run the full mining loop hands-free.

It ships with **two interchangeable detection backends**: classic **HSV colour detection** and a trained **YOLOv11** object-detection model.

> **Disclaimer**: this project is for educational purposes (a hands-on exercise in screen capture, OpenCV, and YOLO object detection). Automating Old School RuneScape violates Jagex's rules and can get your account banned. Use it at your own risk.

## Background

This repo is an experiment. It began as an **HSV colour-detection** bot (`osrs_bot.py`) that finds the RuneLite tile markers and the green/yellow ore-vein highlights purely by colour. That works, but it's brittle: every object needs hand-tuned HSV thresholds, the values are calibrated to one specific display, and detection drifts whenever highlight colours, zoom, or lighting change.

**YOLOv11 was implemented as a test** (`yolo_bot.py`) to see whether a trained object detector could replace those hand-tuned colour rules with something more robust and portable. The YOLO backend runs the exact same workflow and falls back to the HSV path when the model is unsure, so the two approaches can be compared head-to-head on the same bot. Hence the repo name.

## The loop

The bot runs the standard Motherlode Mine cycle, re-detecting everything from scratch on every frame so it tolerates the camera drifting:

1. **Mine**: click green-highlighted ore veins until the inventory is full
2. **Hopper**: deposit pay-dirt into the hopper
3. **Wheel**: repair the broken water wheel when it's highlighted
4. **Sack**: collect the cleaned ore from the sack
5. **Bank**: bank the ore, walk back, and repeat

## Detection backends

|                      | `osrs_bot.py` (HSV)                  | `yolo_bot.py` (YOLOv11)         |
| -------------------- | ------------------------------------ | ------------------------------- |
| Ore veins            | green / yellow HSV circles           | `node_full` / `node_empty`      |
| Hopper / sack / bank | RuneLite tile-marker colours         | trained classes                 |
| Broken wheel         | edge-template match (+ HSV fallback) | `broken_wheel` class            |
| Inventory state      | per-slot saturation sampling         | `inventory_empty/full/not_full` |

`yolo_bot.py` reuses all of `osrs_bot.py`'s config, workflow, and mouse control, swapping in YOLO only for detection, and **falls back to the HSV path** whenever the model detects nothing.

## Requirements

```bash
pip install -r requirements.txt   # pyautogui, opencv-python, numpy, mss, keyboard
pip install ultralytics           # required for the YOLO scripts (train/run/test)
```

You also need a RuneLite client with tile markers / object highlights configured to match the colours in `osrs_bot.py`. A GPU is recommended for training (CPU works but is slow).

## Usage

Launch a bot, then switch to the game window during the 3-second countdown:

```bash
python osrs_bot.py   # HSV colour-detection backend
python yolo_bot.py   # YOLOv11 backend (needs best.pt) with HSV fallback
```

**Stop at any time:** press **F12**, slam the mouse into the **top-left corner** (pyautogui failsafe), or **Ctrl+C**.

### Calibration & debugging tools

```bash
python calibrate.py        # draw detected ore circles  -> calibration_output.png
python test_yolo.py        # live YOLO viewer: per-class hit/miss + confidence slider
python debug_inventory.py  # overlay the inventory slot grid to check alignment
python color_picker.py     # print HSV/hex under the cursor (for tuning marker colours)
```

## Training your own model

The trained weights are **not** included in this repo (see below). To build one:

```bash
python collect_data.py   # SPACE captures frames to training_data/raw*/ ; F12 stops
# Label + augment on Roboflow, export "YOLOv8 PyTorch" -> data.yaml, train/, valid/, test/
python train_yolo.py     # -> runs/detect/osrs_bot/weights/best.pt
cp runs/detect/osrs_bot/weights/best.pt best.pt   # the bots load best.pt from the repo root
```

`train_yolo.py` resumes from an existing root `best.pt` if present (incremental top-up training), otherwise starts from the base `yolo11n.pt`.

The model detects 12 classes: `node_full`, `node_empty`, `hopper`, `broken_wheel`, `sack_full`, `sack_empty`, `bank`, `bank_empty`, `bank_not_empty`, `inventory_empty`, `inventory_full`, `inventory_not_full`.

## Calibration is machine-specific

The screen coordinates and colour ranges are tuned for one specific display and **must be adjusted for your setup** (all in `osrs_bot.py`):

- Inventory grid: `INVENTORY_TOPLEFT`, `INVENTORY_SLOT_W` / `INVENTORY_SLOT_H`
- Game-window bound `GAME_MAX_Y`, and the hardcoded bank walk-back click in `main()`
- HSV ranges for the RuneLite tile markers; re-sample with `color_picker.py`, then verify with `calibrate.py` / `test_yolo.py`

## What's in the repo

This is a **code-only** repository. The Python scripts, `data.yaml`, and reference images are tracked; the **trained model (`best.pt`), the datasets (`train/`, `valid/`, `test/`), and raw screen captures are not**. Train or supply your own.
