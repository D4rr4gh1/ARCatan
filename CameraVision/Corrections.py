"""Turns piece corrections made in the web app into training data for the pieces model.

When a piece or the robber is corrected, the top-down board the latest pieces reading was made
on is saved, exactly as the model saw it, with labels: the model's own boxes from that reading
with every correction in force applied. A piece the model missed gets a box made up from its
slot (the size of the pieces of its kind it did find), so it may need its box tidied up.
More corrections to the same reading update the same files.

captures/corrections/
  images/<stamp>.jpg     the board as the pieces model read it
  labels/<stamp>.txt     YOLO OBB labels: class x1 y1 x2 y2 x3 y3 x4 y4, as fractions of the image
  previews/<stamp>.jpg   the labels drawn on the board, made-up boxes in yellow, to check them by
  notes/<stamp>.json     the corrections, with colours, and which boxes were made up

images/ and labels/ can go straight into the pieces dataset once checked.
"""
import json
import os
import time
import cv2
import numpy as np
from Capture import CAPTURE_DIR

CORRECTIONS_DIR = os.path.join(CAPTURE_DIR, "corrections")
CLASSES = {"city": 0, "settlement": 1, "road": 2, "robber": 3}  # as the gamePieces model's
# Sizes for a made-up box when the reading has no piece of that kind to copy, in hex spacings
# (a road's along its edge, then across it).
DEFAULT_SIZES = {"settlement": (0.2, 0.2), "city": (0.26, 0.2), "road": (0.36, 0.08),
                 "robber": (0.22, 0.22)}
KEPT = (0, 200, 0)       # preview colour of the model's boxes
MADE_UP = (0, 220, 255)  # preview colour of made-up boxes

_last = {"reading": None, "stamp": None}  # the reading last saved, so it is updated in place


def box_size(corners):
  """(long side, short side) of a box's four corners."""
  sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
  return float(max(sides[0], sides[1])), float(min(sides[0], sides[1]))


def made_up_box(board, kind, slot, found):
  """A box for a piece the model missed: centred on its slot, the median size of the `found`
  boxes of its kind (or DEFAULT_SIZES), a road's turned along its edge."""
  sizes = [box_size(np.float32(c)) for k, _, _, _, c in found if k == kind]
  if sizes:
    length, width = np.median(sizes, axis=0)
  else:
    length, width = np.float32(DEFAULT_SIZES[kind]) * board.layout.spacing
  if kind == "road":
    a, b = (np.float32(board.vertices[v]) for v in board.edges[slot])
    centre, along = (a + b) / 2, (b - a) / np.linalg.norm(b - a)
  else:
    centre = np.float32(board.centres[slot] if kind == "robber" else board.vertices[slot])
    along = np.float32([1, 0])
  across = np.float32([-along[1], along[0]])
  half_l, half_w = along * length / 2, across * width / 2
  return np.float32([centre - half_l - half_w, centre + half_l - half_w,
                     centre + half_l + half_w, centre - half_l + half_w])


def corrected_pieces(board, game):
  """The latest reading's pieces with the web app's corrections applied: (kind, colour, corners,
  made up) each, and the corrections as notes."""
  pieces = [(kind, colour, slot, np.float32(corners), False)
            for kind, colour, slot, _, corners in board.pieces]
  notes = []
  for (where, slot), (piece, _) in game.corrections.items():
    kinds = ("road",) if where == "edge" else ("settlement", "city")
    there = [p for p in pieces if p[0] in kinds and p[2] == slot]
    pieces = [p for p in pieces if p not in there]
    if piece is not None:
      kind, colour = piece
      corners = there[0][3] if there else made_up_box(board, kind, slot, board.pieces)
      pieces.append((kind, colour, slot, corners, not there))
    notes.append({"where": where, "slot": slot, "read": [p[0] for p in there],
                  "set": None if piece is None else {"kind": piece[0], "colour": piece[1]}})
  if board.robber_set is not None:  # the robber placed by hand
    hex = board.robber_set[0]
    there = [p for p in pieces if p[0] == "robber" and p[2] == hex]
    pieces = [p for p in pieces if p[0] != "robber"] + (
      there[:1] or [("robber", None, hex, made_up_box(board, "robber", hex, board.pieces), True)])
    notes.append({"where": "hex", "slot": hex, "set": {"kind": "robber"}})
  return [(kind, colour, corners, made) for kind, colour, _, corners, made in pieces], notes


def save(board, game):
  """Saves the latest pieces reading with the corrections applied (see the module docstring).
  Returns the labels file's path, or None if there is no reading to save."""
  image = getattr(board, "pieces_image", None)
  if image is None:
    return None
  if _last["reading"] != board.pieces_reading:
    _last["reading"], _last["stamp"] = board.pieces_reading, int(time.time() * 1000)
  stamp = f"{board.layout.name}_{_last['stamp']}"
  pieces, notes = corrected_pieces(board, game)
  height, width = image.shape[:2]
  lines, preview = [], image.copy()
  for kind, _, corners, made in pieces:
    points = np.float32(corners) / [width, height]
    lines.append(f"{CLASSES[kind]} " + " ".join(f"{v:.6f}" for v in points.clip(0, 1).flatten()))
    cv2.polylines(preview, [np.int32(corners)], True, MADE_UP if made else KEPT, 2, cv2.LINE_AA)
  paths = {}
  for folder, extension in (("images", "jpg"), ("labels", "txt"), ("previews", "jpg"),
                            ("notes", "json")):
    os.makedirs(os.path.join(CORRECTIONS_DIR, folder), exist_ok=True)
    paths[folder] = os.path.join(CORRECTIONS_DIR, folder, f"{stamp}.{extension}")
  cv2.imwrite(paths["images"], image)
  cv2.imwrite(paths["previews"], preview)
  with open(paths["labels"], "w") as file:
    file.write("\n".join(lines) + "\n")
  with open(paths["notes"], "w") as file:
    json.dump({"layout": board.layout.name, "corrections": notes,
               "pieces": [{"kind": k, "colour": c, "made_up": m} for k, c, _, m in pieces]},
              file, indent=1)
  return paths["labels"]
