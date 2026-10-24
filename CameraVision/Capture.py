"""TEMPORARY: saves images for building datasets. To remove it, delete this file and the two
lines in CameraVision.py marked "capture".

Keys: s saves the whole camera frame. With the board locked, p saves the top-down board and
h saves the hex and token crops the resource and number models read.
Images go into captures/, named after the board layout where there is one.
"""
import os
import time
import cv2
from BoardDetection import HEX_CROP, TOKEN_CROP, crop_hexes, warp_board

CAPTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")


def save(folder, name, image):
  os.makedirs(os.path.join(CAPTURE_DIR, folder), exist_ok=True)
  path = os.path.join(CAPTURE_DIR, folder, name)
  cv2.imwrite(path, image)
  return path


def handle_key(key, frame, board):
  """Saves a capture if `key` is one of the capture keys."""
  stamp = int(time.time() * 1000)
  if key == ord("s"):
    print("Saved", save("frames", f"frame_{stamp}.jpg", frame))
  elif key in (ord("p"), ord("h")):
    if board is None:
      print("Lock the board with b first")
      return
    flat = warp_board(frame, board.homography)
    layout = board.layout
    if key == ord("p"):
      print("Saved", save("board", f"{layout.name}_{stamp}.jpg", flat))
    else:
      for folder, fraction in (("hexes", HEX_CROP), ("tokens", TOKEN_CROP)):
        for i, crop in enumerate(crop_hexes(flat, layout, fraction, board.warp)):
          save(folder, f"{layout.name}_{stamp}_{i:02d}.jpg", crop)
      print(f"Saved {len(layout.units)} hex and token crops to {CAPTURE_DIR}/hexes and /tokens")
