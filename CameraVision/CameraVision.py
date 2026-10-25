"""Main vision loop: reads the camera and feeds each frame to the detection modules.

Once the board is locked, its pieces are read every PIECES_INTERVAL seconds rather than every
frame: the pieces model is slow (about 70 ms) and pieces only change between turns. The board
window is redrawn with each reading. Each new roll pops up a window for ROLL_SECONDS, lighting
the hexes that produce, and plays the roll effect (Effects.py) on the projector. Once the
projector is calibrated and the board locked, the projector lights only the board. While an
effect plays the board is dark, so its pieces aren't read, and the dice aren't read either, as
they have just settled and the frames are better spent on the effect.

The players (names, piece colours and seats) are set in the web app (WebApp.py), served to the
local network while this runs; its address is printed at the start. Each player's name and
public score (Game.py) is projected on the table in front of their side of the board. The web
app draws the board from what has been read (tiles, robber and the pieces that count), shows the
scores, and can play a roll by hand (to fix a misread) or skip an effect. Mistakes in the tiles, the robber or
the pieces can be corrected on its board.

Keys: c lock/unlock the tray size, b lock/unlock the board, k calibrate the projector,
a align the projector's light to the locked board, space skip the roll effect, e switch the
effect's style (EFFECT_STYLES), r play a test roll, g play the game's opening (StartEffect.py),
m tray colour sliders, q quit.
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
from BoardDetection import PLAYER_COLOURS, find_board, lattice_slots, lock_board
from Effects import RollEffect
from Game import Game
from WebApp import WebApp
from VideoEffects import VideoRollEffect
from StartEffect import start_effect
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


WEB_INTERVAL = 0.5  # seconds between snapshots for the web app


def roll_effect(total, board, style):
  """The roll effect for a roll of `total` in one of EFFECT_STYLES, starting now."""
  if style == "video":
    return VideoRollEffect(total, board, time.time())
  return RollEffect(total, board, time.time(), style)


def board_state(board, game):
  """The board as the web app draws it: the layout's ideal geometry (top-down board pixels,
  the same way round as the projector's view, so seat k is the frame side from corner k), the
  tiles read, the robber, and the pieces that count. Slots number as in Board."""
  layout = board.layout
  vertices, edges = lattice_slots(layout)
  robber = board.robber_hex()
  return {
    "layout": layout.name,
    "spacing": float(layout.spacing),
    "outline": np.round(layout.outline, 1).tolist(),
    "hexes": [{"x": round(float(x), 1), "y": round(float(y), 1), "resource": resource,
               "number": number, "fixed": i in board.fixed_tiles}
              for i, ((x, y), (resource, _), (number, _))
              in enumerate(zip(layout.hex_centres(), board.resources, board.numbers))],
    "resource_names": sorted(layout.resource_counts),
    "number_options": sorted(layout.token_counts),
    "vertices": np.round(np.float32(vertices), 1).tolist(),
    "edges": [[int(a), int(b)] for a, b in edges],
    "robber": None if robber is None else int(robber),
    "robber_set": board.robber_set is not None,
    "pieces": [{"kind": kind, "colour": colour, "slot": int(slot)}
               for kind, colour, slot in game.pieces()],
    "corrections": [[where, int(slot)] for where, slot in game.corrections],
  }


def edit_game(command, body, board, game):
  """Carries out a web app command that sets up or corrects the game: "players", "tile",
  "robber" or "piece". Returns a message for the terminal, or None if `command` isn't one of
  them. Corrections need a locked board and are checked before they are made."""
  if command == "players":
    game.set_players(body.get("players", []))
    message = "Players set in the web app: " + (", ".join(p.name for p in game.players) or "none")
  elif command not in ("tile", "robber", "piece"):
    return None
  elif board is None:
    return "Lock the board with b first"
  elif command == "tile":
    hex, resource, number = body.get("hex"), body.get("resource"), body.get("number")
    if not (isinstance(hex, int) and 0 <= hex < len(board.resources)
            and resource in board.layout.resource_counts
            and (number in board.layout.token_counts or number is None)):
      return f"Ignored a bad tile correction: {body}"
    board.set_tile(hex, resource, number)
    message = f"Hex {hex + 1} set to {resource} {board.numbers[hex][0] or ''}".rstrip()
  elif command == "robber":
    hex = body.get("hex")
    if not (isinstance(hex, int) and 0 <= hex < len(board.resources)):
      return f"Ignored a bad robber placement: {body}"
    board.set_robber(hex)
    message = f"Robber placed on hex {hex + 1}"
  else:
    where, slot, kind, colour = body.get("where"), body.get("slot"), body.get("kind"), body.get("colour")
    slots = len(board.vertices) if where == "vertex" else len(board.edges) if where == "edge" else 0
    kinds = ("settlement", "city") if where == "vertex" else ("road",)
    if not (isinstance(slot, int) and 0 <= slot < slots
            and (kind in (None, "auto") or (kind in kinds and colour in PLAYER_COLOURS))):
      return f"Ignored a bad piece correction: {body}"
    if kind == "auto":
      game.clear_correction(where, slot)
      message = f"{where.title()} {slot} back to the camera's reading"
    else:
      game.set_piece(where, slot, None if kind is None else (kind, colour))
      message = f"{where.title()} {slot} set to " + ("empty" if kind is None else f"{colour} {kind}")
  if board is not None:
    game.scores = game.score(board)
  return message


def snapshot(board, game, style, effect, last_roll, calibrated):
  """What the web app shows, as JSON-ready values."""
  return {
    "board": None if board is None else board_state(board, game),
    "players": [player.to_json() for player in game.players],
    "scores": game.scores,
    "colours": list(PLAYER_COLOURS),
    "styles": list(EFFECT_STYLES),
    "style": style,
    "effect": None if effect is None else effect.total,
    "last_roll": last_roll,
    "calibrated": calibrated,
  }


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
  last_roll = None
  show_mask = False
  game = Game.load()  # players and the longest road holder, from the last run
  web = WebApp()
  last_web = 0  # when the web app's snapshot was last updated
  print(f"Web app: {web.url} (on this laptop: http://localhost:{web.server.server_port})")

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
        last_roll, shown_roll = sum(roll), (sum(roll), time.time())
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
      last_web = 0  # the web app shows the new reading straight away

    for command, body in web.commands():
      message = edit_game(command, body, board, game)
      if message is not None:
        print(message)
      elif command == "roll":
        total = body.get("total")
        if board is None:
          print("Lock the board with b first")
        elif isinstance(total, int) and 2 <= total <= 12:
          print(f"Roll set in the web app: {total}")
          last_roll, shown_roll = total, (total, time.time())
          effect = roll_effect(total, board, style)
      elif command == "skip" and effect is not None:
        effect.skip()
      elif command == "style" and body.get("style") in EFFECT_STYLES:
        style = body["style"]
      last_web = 0  # show the change straight away
    if time.time() - last_web >= WEB_INTERVAL:
      web.publish(snapshot(board, game, style, effect, last_roll, camera_to_projector is not None))
      last_web = time.time()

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
    elif key == ord("g"):
      if board is None:
        print("Lock the board with b first")
      else:
        effect = start_effect(board)  # an effect like a roll's, so pieces and dice wait for it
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

  web.close()
  camera.release()
  cv2.destroyAllWindows()


if __name__ == "__main__":
  main()
