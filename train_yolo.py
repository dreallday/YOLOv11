"""
train_yolo.py - Train a YOLOv11 model to detect OSRS Motherlode Mine objects

SETUP (run once):
  pip install ultralytics

WORKFLOW:
  1. Collect ~100+ screenshots per class with collect_data.py
  2. Upload training_data/raw/ to https://roboflow.com (free account)
  3. Label each image - draw boxes around:
       bank, bank_empty, bank_not_empty, broken_wheel, hopper,
       inventory_empty, inventory_full, inventory_not_full,
       node_empty, node_full, sack_empty, sack_full
  4. Export from Roboflow: Format = "YOLOv8 PyTorch", unzip into this folder
     so you have:  ./data.yaml  ./train/  ./valid/  ./test/
  5. Run:  python train_yolo.py
  6. Model saved to runs/detect/osrs_bot/weights/best.pt
  7. Copy best.pt to the same folder as yolo_bot.py

TIPS:
  - Aim for 80-150 labeled images per class for good results
  - Collect frames from different zoom levels and lighting conditions
  - Label the RuneLite highlight outline tightly around the object
  - GPU strongly recommended (NVIDIA); CPU training works but is slow (~1hr)
"""

from ultralytics import YOLO
import os

if __name__ == "__main__":
    # Path to the data.yaml exported from Roboflow
    DATA_YAML = os.path.join(os.path.dirname(__file__), "data.yaml")

    if not os.path.exists(DATA_YAML):
        print("ERROR: data.yaml not found.")
        print("Export your labeled dataset from Roboflow in 'YOLOv8 PyTorch' format")
        print("and unzip it into this folder.")
        exit(1)

    # Start from best.pt if it exists (keeps previous training),
    # otherwise fall back to the pretrained YOLOv11n base model.
    _resume = os.path.join(os.path.dirname(__file__), "best.pt")
    model = YOLO(_resume) if os.path.exists(_resume) else YOLO("yolo11n.pt")
    print(f"Starting from: {_resume if os.path.exists(_resume) else 'yolo11n.pt'}")

    results = model.train(
        data       = DATA_YAML,
        epochs     = 200,   # lower for top-up runs; raise to 100 for full retrains
        imgsz      = 640,
        batch      = 8,        # lower if you run out of VRAM
        patience   = 50,       # stop early if no improvement for 20 epochs
        project    = os.path.join(os.path.dirname(__file__), "runs", "detect"),
        name       = "osrs_bot",
        exist_ok   = True,
        device     = 0,        # 0 = first GPU; set to "cpu" if no GPU
    )

    print("\nTraining complete.")
    print(f"Best model: {results.save_dir}/weights/best.pt")
    print("Copy that file to your yolo_bot.py folder, then run the bot.")