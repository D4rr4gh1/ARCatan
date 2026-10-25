"""Main vision loop: reads the camera and feeds each frame to the detection modules.

Once the board is locked, its pieces are read every PIECES_INTERVAL seconds rather than every
frame: the pieces model is slow (about 70 ms) and pieces only change between turns. The board
window is redrawn with each reading. Each new roll pops up a window for ROLL_SECONDS, lighting
the hexes that produce, and plays the roll effect (Effects.py) on the projector. Once the
projector is calibrated and the board locked, the projector lights only the board. While an
effect plays the board is dark, so its pieces aren't read, and the dice aren't read either, as
they have just settled and the frames are better spent on the effect.

The players (names, piece colours and seats) are read from game.json (Game.py). Each player's
name and public score is projected on the table in front of their side of the board.

Keys: c lock/unlock the tray size, b lock/unlock the board, k calibrate the projector,
a align the projector's light to the locked board, space skip the roll effect, e switch the
effect's style (EFFECT_STYLES), r play a test roll, m tray colour sliders, q quit.
The board's layout (base or 5-6 players) is told from its tiles when it is locked.
"""
import os
import random
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from LatestFrame import LatestFrame
from DiceRolling import DiceTracker, MASK_WINDOW, open_mask_tuner, close_mask_tuner
from BoardDetection import find_board, lock_board
from Effects import RollEffect
from Game import Game
from VideoEffects import VideoRollEffect
from Projection import (CALIBRATION_VIEW_FILE, Projector, align_light, calibrate, capture,
                        load_calibration, render, save_calibration)
import Capture  # capture: TEMPORARY dataset capture keys, see Capture.py

CAMERA_INDEX = 0  # 0 for the iPhone camera, 1 for the built-in webcam
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
BOARD_WINDOW = "Board (top-down)"
PIECES_INTERVAL = 0.5  # seconds between pieces readings
ROLL_WINDOW = "Roll"
ROLL_SECONDS = 4  # how long the roll window stays up
# Widest a window is drawn on the laptop. Drawing a window takes time in proportion to its pixels
# (about 22 ms for a full camera frame), and every frame spent drawing delays the keys.
CAMERA_DISPLAY_WIDTH = 1280
BOARD_DISPLAY_WIDTH = 700

# The roll effect styles "e" cycles through: the reference video's (VideoEffects.py), then the
# original set's two (Effects.py).
EFFECT_STYLES = ("video", "flashy", "subtle")

# Ultralytics defaults to the CPU on a Mac; the GPU (mps) is about 4x faster per frame.
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def roll_effect(total, board, style):
  """The roll effect for a roll of `total` in one of EFFECT_STYLES, starting now."""
  if style == "video":
    return VideoRollEffect(total, board, time.time())
  return RollEffect(total, board, time.time(), style)


def show(window, image, width):
  """Draws an image in a window, shrunk to at most `width` pixels wide."""
  if image.shape[1] > width:
    image = cv2.resize(image, (width, image.shape[0] * width // image.shape[1]))
  cv2.imshow(window, image)


def main():
  dice_model = YOLO(os.path.join(MODELS_DIR, "diceDetection.pt"))
  resource_model = YOLO(os.path.join(MODELS_DIR, "resourceClassifier.pt"))
  number_model = YOLO(os.path.join(MODELS_DIR, "tileNumbers.pt"))
  pieces_model = YOLO(os.path.join(MODELS_DIR, "gamePieces.pt"))

  cap = cv2.VideoCapture(CAMERA_INDEX)
  if not cap.isOpened():
    print("Cannot open camera")
    return
  camera = LatestFrame(cap)
  projector = Projector()
  camera_to_projector = load_calibration(projector.size)  # calibrated with "k"
  if camera_to_projector is None:
    print("Projector not calibrated: press k with the projector on the table")

  dice = DiceTracker(dice_model, DEVICE)
  board = None  # locked with "b"
  last_pieces = 0  # when the board's pieces were last read
  shown_roll = None  # (total, when it was rolled) while the roll window is up
  effect = None  # the roll effect playing on the projector
  style = EFFECT_STYLES[0]  # the roll effect's style, switched with "e"
  show_mask = False
  game = Game.load()  # players and the longest road holder, from the last run

  while True:
    ret, frame = camera.read()
    if not ret:
      print("Can't receive frame. Exiting ...")
      break

    roll = dice.update(frame) if effect is None else None
    if roll is not None:
      print(f"Rolled {sum(roll)} ({roll[0]} + {roll[1]})")
      if board is None:
        print("Lock the board with b to see which hexes produce")
      else:
        shown_roll = (sum(roll), time.time())
        effect = roll_effect(sum(roll), board, style)
    if effect is not None and effect.done(time.time()):
      effect = None
    if (board is not None and effect is None
        and time.time() - last_pieces >= PIECES_INTERVAL):
      board.read_pieces(pieces_model, frame, DEVICE)
      game.update(board)
      last_pieces = time.time()
      # Redrawn only with each pieces reading, not every frame, as it is slow to draw.
      show(BOARD_WINDOW, board.view(frame), BOARD_DISPLAY_WIDTH)

    view = frame.copy()  # annotations go on a copy, so the models always see a clean frame
    dice.draw(view)
    show("iPhone Camera", view, CAMERA_DISPLAY_WIDTH)
    if shown_roll is not None:
      if board is not None and time.time() - shown_roll[1] < ROLL_SECONDS:
        show(ROLL_WINDOW, board.roll_view(frame, shown_roll[0]), BOARD_DISPLAY_WIDTH)
      else:
        cv2.destroyWindow(ROLL_WINDOW)
        shown_roll = None
    if show_mask:
      show(MASK_WINDOW, dice.color_mask, CAMERA_DISPLAY_WIDTH)
    projector.show(render(projector.size, camera_to_projector, board, effect, labels=game.labels()))

    key = cv2.waitKey(1)
    Capture.handle_key(key, frame, board)  # capture
    if key == ord("m"):
      show_mask = not show_mask
      if show_mask:
        open_mask_tuner()
      else:
        close_mask_tuner()
    elif key == ord("c"):
      print(dice.toggle_lock())
    elif key == ord(" ") and effect is not None:
      effect.skip()
    elif key == ord("e"):
      style = EFFECT_STYLES[(EFFECT_STYLES.index(style) + 1) % len(EFFECT_STYLES)]
      print(f"Roll effect style: {style}")
    elif key == ord("r"):
      if board is None:
        print("Lock the board with b first")
      else:
        total = random.randint(1, 6) + random.randint(1, 6)
        print(f"Test roll: {total}")
        effect = roll_effect(total, board, style)
    elif key == ord("k"):
      # The board, if it can be found in normal light, limits the calibration to the table.
      homography, error, used = calibrate(camera, projector, find_board(frame, dice.locked_hull()))
      if homography is None:
        print(f"Calibration failed: the camera saw {used} of the projected markers on the table "
              f"(needs 4). See {CALIBRATION_VIEW_FILE}")
      else:
        camera_to_projector = homography
        save_calibration(homography, projector.size)
        print(f"Projector calibrated from {used} markers (mean error {error:.1f} projector pixels)")
    elif key == ord("a"):
      if board is None or camera_to_projector is None or effect is not None:
        print("Calibrate (k) and lock the board (b) first, and wait for any roll effect to end")
      else:
        # Measured with the labels off, as light on the table round the board would be taken
        # for light that missed it.
        lit = capture(camera, projector, render(projector.size, camera_to_projector, board))
        homography, error = align_light(np.uint8(lit), camera_to_projector, board)
        if homography is None:
          print("Couldn't see where the light lands: dim the room and clear the table round the board")
        elif homography is camera_to_projector:
          print(f"The light is already on the board (within {error:.0f} camera px)")
        else:
          camera_to_projector = homography
          save_calibration(homography, projector.size)
          print(f"Light aligned to the board (it was up to {error:.0f} camera px off). "
                "Press a again to check it")
    elif key == ord("b"):
      if board is not None:
        board, effect = None, None
        cv2.destroyWindow(BOARD_WINDOW)
        print("Board unlocked")
      else:
        # The locked tray is left out, as it can merge with the board when they touch.
        board = lock_board(frame, resource_model, number_model, DEVICE, exclude=dice.locked_hull())
        if board is None:
          print("No board found, nothing to lock (is something covering a corner of the frame?)")
        else:
          print(f"Board locked ({board.layout.name}). Resources by row:",
                [r for r, _ in board.resources])
          print("Numbers by row:", [n for n, _ in board.numbers])
          last_pieces = 0  # read the pieces straight away
    elif key == ord("q"):
      break

  camera.release()
  cv2.destroyAllWindows()


if __name__ == "__main__":
  main()
