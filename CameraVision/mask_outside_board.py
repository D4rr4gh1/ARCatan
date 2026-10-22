"""TEMPORARY: blacks out everything outside the board hexagon in the top-down pieces captures,
so pieces lying off the board (supply, dice tray, cards) can't show up as unlabelled pieces.

The hexagon matches rectify_board(): regular, centred, corners at 0, 60, ... degrees. It is
grown by MARGIN so pieces on the coastline aren't clipped. The board stays centred, so
rotate_dataset.py still works on the output.

Usage: python mask_outside_board.py <input folder> <output folder>
"""
import os
import sys
import cv2
import numpy as np
from BoardDetection import CANVAS_SIZE

MARGIN = 1.03  # hexagon size relative to the board frame


def hexagon_mask(size):
  radius = size / 2 * 0.95 * MARGIN
  angles = np.radians(np.arange(6) * 60)
  points = np.int32([[size / 2 + radius * np.cos(a), size / 2 + radius * np.sin(a)] for a in angles])
  mask = np.zeros((size, size), np.uint8)
  cv2.fillPoly(mask, [points], 255)
  return mask


def main(source, output):
  os.makedirs(output, exist_ok=True)
  mask = hexagon_mask(CANVAS_SIZE)
  count = 0
  for filename in sorted(os.listdir(source)):
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
      continue
    image = cv2.imread(os.path.join(source, filename))
    if image.shape[:2] != (CANVAS_SIZE, CANVAS_SIZE):
      print(f"Skipped {filename}: not a {CANVAS_SIZE}px top-down capture")
      continue
    cv2.imwrite(os.path.join(output, filename), cv2.bitwise_and(image, image, mask=mask))
    count += 1
  print(f"Masked {count} images into {output}")


if __name__ == "__main__":
  main(sys.argv[1], sys.argv[2])
