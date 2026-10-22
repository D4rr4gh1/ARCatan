"""TEMPORARY: trains the pieces model (city, settlement, road, robber) on the labelled top-down boards.

Expects captures/pieces_dataset/ with train/ (rotated copies, see rotate_dataset.py) and val/,
each holding images/ and labels/. The dataset's data.yaml is rewritten on every run, so the
folder can be copied between machines. The best weights are saved to runs/pieces/weights/best.pt.

Usage: python train_pieces.py
"""
import os
import torch
from ultralytics import YOLO

DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures", "pieces_dataset")
CLASSES = ["city", "settlement", "road", "robber"]  # same order as the labels in CVAT
BASE_MODEL = "yolo11n-obb.pt"  # small oriented-box model, downloaded on the first run
IMAGE_SIZE = 1024              # roads are small, so keep the resolution high
EPOCHS = 100
BATCH = 16                     # lower this if the GPU runs out of memory

# Ultralytics defaults to the CPU. PyTorch reports NVIDIA (CUDA) and AMD (ROCm) GPUs both as
# "cuda"; the Mac GPU is "mps".
if torch.cuda.is_available():
  DEVICE = 0
elif torch.backends.mps.is_available():
  DEVICE = "mps"
else:
  DEVICE = "cpu"
  print("WARNING: no GPU found by PyTorch, training on the CPU will be very slow")


def write_data_yaml():
  """Writes data.yaml with this machine's path to the dataset. Returns its path."""
  path = os.path.join(DATASET, "data.yaml")
  names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
  with open(path, "w") as f:
    f.write(f"path: {DATASET.replace(os.sep, '/')}\ntrain: train/images\nval: val/images\nnames:\n{names}\n")
  return path


if __name__ == "__main__":
  print(f"Training on device: {DEVICE}")
  model = YOLO(BASE_MODEL)
  model.train(data=write_data_yaml(), imgsz=IMAGE_SIZE, epochs=EPOCHS, batch=BATCH, device=DEVICE,
              project="runs", name="pieces", exist_ok=True)
