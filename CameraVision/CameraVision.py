"""Main vision loop: reads the camera and feeds each frame to the detection modules.

Once the board is locked, its pieces are read every PIECES_INTERVAL seconds rather than every
frame: the pieces model is slow (about 50 ms) and pieces only change between turns. Each new
roll pops up a window for ROLL_SECONDS, lighting the hexes that produce.

Keys: c lock/unlock the tray size, b lock/unlock the board, m tray colour sliders, q quit.
The board's layout (base or 5-6 players) is told from its shape when it is locked.
"""
import os
import time
import cv2
import torch
from ultralytics import YOLO
from LatestFrame import LatestFrame
from DiceRolling import DiceTracker, MASK_WINDOW, open_mask_tuner, close_mask_tuner
from BoardDetection import lock_board
import Capture  # capture: TEMPORARY dataset capture keys, see Capture.py

CAMERA_INDEX = 0  # 0 for the iPhone camera, 1 for the built-in webcam
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
BOARD_WINDOW = "Board (top-down)"
PIECES_INTERVAL = 0.5  # seconds between pieces readings
ROLL_WINDOW = "Roll"
ROLL_SECONDS = 4  # how long the roll window stays up

# Ultralytics defaults to the CPU on a Mac; the GPU (mps) is about 4x faster per frame.
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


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

  dice = DiceTracker(dice_model, DEVICE)
  board = None  # locked with "b"
  last_pieces = 0  # when the board's pieces were last read
  shown_roll = None  # (total, when it was rolled) while the roll window is up
  show_mask = False

  while True:
    ret, frame = camera.read()
    if not ret:
      print("Can't receive frame. Exiting ...")
      break

    roll = dice.update(frame)
    if roll is not None:
      print(f"Rolled {sum(roll)} ({roll[0]} + {roll[1]})")
      if board is None:
        print("Lock the board with b to see which hexes produce")
      else:
        shown_roll = (sum(roll), time.time())
    if board is not None and time.time() - last_pieces >= PIECES_INTERVAL:
      board.read_pieces(pieces_model, frame, DEVICE)
      last_pieces = time.time()

    view = frame.copy()  # annotations go on a copy, so the models always see a clean frame
    dice.draw(view)
    cv2.imshow("iPhone Camera", view)
    if board is not None:
      cv2.imshow(BOARD_WINDOW, board.view(frame))
    if shown_roll is not None:
      if board is not None and time.time() - shown_roll[1] < ROLL_SECONDS:
        cv2.imshow(ROLL_WINDOW, board.roll_view(frame, shown_roll[0]))
      else:
        cv2.destroyWindow(ROLL_WINDOW)
        shown_roll = None
    if show_mask:
      cv2.imshow(MASK_WINDOW, dice.color_mask)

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
    elif key == ord("b"):
      if board is not None:
        board = None
        cv2.destroyWindow(BOARD_WINDOW)
        print("Board unlocked")
      else:
        board = lock_board(frame, resource_model, number_model, DEVICE)
        if board is None:
          print("No board found, nothing to lock")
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
