"""TEMPORARY: trains the pieces model (city, settlement, road, robber) on the labelled top-down boards.

Expects captures/pieces_dataset/ with train/ (rotated copies, see rotate_dataset.py), val/ and
data.yaml. The best weights are saved to runs/pieces/weights/best.pt.

Usage: python train_pieces.py
"""
import os
import torch
from ultralytics import YOLO

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures", "pieces_dataset", "data.yaml")
BASE_MODEL = "yolo11n-obb.pt"  # small oriented-box model, downloaded on the first run
IMAGE_SIZE = 1024              # roads are small, so keep the resolution high
EPOCHS = 100
BATCH = 8                      # lower this if the GPU runs out of memory

# Ultralytics defaults to the CPU on a Mac; the GPU (mps) is much faster.
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


if __name__ == "__main__":
  model = YOLO(BASE_MODEL)
  model.train(data=DATA, imgsz=IMAGE_SIZE, epochs=EPOCHS, batch=BATCH, device=DEVICE,
              project="runs", name="pieces", exist_ok=True)
