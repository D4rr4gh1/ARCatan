"""Main vision loop: reads the camera and feeds each frame to the detection modules.

Once the board is locked, its pieces are read every PIECES_INTERVAL seconds rather than every
frame: the pieces model is slow (about 70 ms) and pieces only change between turns. The board
window is redrawn with each reading. Each new roll pops up a window for ROLL_SECONDS, lighting
the hexes that produce, and plays the roll effect (Effects.py) on the projector. Once the
projector is calibrated and the board locked, the projector lights only the board. While an
effect plays the board is dark, so its pieces aren't read, and the dice aren't read either, as
they have just settled and the frames are better spent on the effect.

A game is set up before it starts. The board is locked (Lock board in the web app, or b), as
the layout chosen in the web app or as told from its tiles; its tiles are checked and corrected
on the web app's board, and the players set; then Start game (or g) starts it, through
start_game(). Until then no roll is played and no piece counts towards a score: the board is
read only so its window and the robber stay up to date. Unlocking and locking again (after the
board is bumped, say) keeps the game going: only a fresh run starts in setup.

The players (names, piece colours and seats) are set in the web app (WebApp.py), served to the
local network while this runs; its address is printed at the start. Each player's name and
public score (Game.py) is projected on the table in front of their side of the board. The web
app draws the board from what has been read (tiles, robber and the pieces that count), shows the
scores, and can play a roll by hand (to fix a misread) or skip an effect. Mistakes in the tiles, the robber or
the pieces can be corrected on its board. Where the projector's light misses the board, its
corners can be dragged into place in the web app (a manual correction, saved with the
calibration; Projection.manual_correction), even before k has ever worked.

Keys: c lock/unlock the tray size, b lock/unlock the board, g start the game (it plays the
game's opening, StartEffect.py), k calibrate the projector (dropping any manual correction),
a align the projector's light to the locked board (taking in any manual correction), space skip
the roll effect, e switch the effect's style (EFFECT_STYLES), r play a test roll (even in setup),
m tray colour sliders, ? show or hide the Help window (Help.py), q quit. The b and g keys do
the same as the web app's buttons, as a fallback.
"""
import os
import random
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from LatestFrame import LatestFrame
from Motion import BoardWatch
from DiceRolling import DiceTracker, MASK_WINDOW, open_mask_tuner, close_mask_tuner
from BoardDetection import LAYOUTS, PLAYER_COLOURS, find_board, lattice_slots, lock_board
from Effects import RollEffect
from Game import LAYOUT_CHOICES, Game
from WebApp import WebApp
from VideoEffects import VideoRollEffect
from StartEffect import start_effect
from Projection import (CALIBRATION_VIEW_FILE, HANDLE_CORNERS, LIGHT_TOLERANCE, MAX_HANDLE_SHIFT,
                        Projector, align_light, calibrate, capture, guessed_calibration,
                        light_corners, load_calibration, manual_correction, render,
                        save_calibration)
import Capture  # capture: TEMPORARY dataset capture keys, see Capture.py
import Corrections
import Help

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

# The roll effect styles "e" cycles through, the first being the default: the original set's two
# (Effects.py), then the reference video's (VideoEffects.py).
EFFECT_STYLES = ("flashy", "subtle", "video")

# The layout lock_board() is limited to for each of the web app's layout choices.
LOCK_LAYOUTS = {"auto": None, **{layout.name: layout for layout in LAYOUTS}}

# Ultralytics defaults to the CPU on a Mac; the GPU (mps) is about 4x faster per frame.
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


WEB_INTERVAL = 0.5  # seconds between snapshots for the web app


def roll_effect(total, board, style):
  """The roll effect for a roll of `total` in one of EFFECT_STYLES, starting now. A 7 marks the
  robber's hex first, so the effect ends with it lit and it stays lit until the robber moves."""
  if total == 7:
    board.mark_robber()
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
  """Carries out a web app command that sets up or corrects the game: "players", "layout",
  "tile", "robber" or "piece". Returns a message for the terminal, or None if `command` isn't
  one of them. Corrections need a locked board and are checked before they are made."""
  if command == "players":
    game.set_players(body.get("players", []))
    message = "Players set in the web app: " + (", ".join(p.name for p in game.players) or "none")
  elif command == "layout":
    if body.get("layout") not in LAYOUT_CHOICES:
      return f"Ignored a bad layout: {body}"
    game.set_layout(body["layout"])
    message = f"Layout set to {game.layout}" + ("" if board is None else
                                                ", used when the board is next locked")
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
    message = f"Robber placed on hex {hex + 1}" + saved_for_training(board, game)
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
      message = (f"{where.title()} {slot} set to " + ("empty" if kind is None else f"{colour} {kind}")
                 + saved_for_training(board, game))
  if board is not None:
    game.scores = game.score(board)
  return message


def saved_for_training(board, game):
  """Saves the latest pieces reading with the corrections, for the pieces dataset
  (Corrections.py). Returns where it went, for the correction's message."""
  path = Corrections.save(board, game)
  return "" if path is None else f" (saved for training: {os.path.basename(path)[:-4]})"


def lock(frame, resource_model, number_model, dice, game):
  """Locks the board in a camera frame as the layout chosen in the web app ("auto" tells it
  from the tiles). Returns the Board, or None if no board was found."""
  # The locked tray is left out, as it can merge with the board when they touch.
  board = lock_board(frame, resource_model, number_model, DEVICE,
                     layout=LOCK_LAYOUTS[game.layout], exclude=dice.locked_hull())
  if board is None:
    print("No board found, nothing to lock (is something covering a corner of the frame?)")
    return None
  game.board_locked(board)
  print(f"Board locked ({board.layout.name}). Resources by row:", [r for r, _ in board.resources])
  print("Numbers by row:", [n for n, _ in board.numbers])
  if game.started:
    print("The game carries on")
  else:
    print("Check the tiles and players in the web app, then start the game there (or press g)")
  return board


def start_animation(board, game):
  """The animation the projector plays as the game starts: the sunrise from Catan's box art
  (StartEffect.py). It is played as a roll effect is, so pieces and dice aren't read while it
  plays."""
  return start_effect(board)


def start_game(board, game):
  """Starts the game once its setup has been checked: the one place a game starts, whether
  from the web app's Start game or the g key. From here on rolls are played and pieces count
  towards the scores. Returns a message for the terminal and the start animation to play, or
  None."""
  if board is None:
    return "Lock the board before starting the game", None
  if game.started:
    return "The game has already started", None
  game.started = True
  names = ", ".join(p.name for p in game.players) or "no players set"
  return f"Game started on the {board.layout.name} board ({names})", start_animation(board, game)


def adjust_projection(command, body, board, camera_to_projector, manual, size, frame_size):
  """Carries out a web app command that corrects the light by hand: "projection" moves the light
  of the frame corners HANDLE_CORNERS to body["corners"] (top-down board pixels), and
  "projection_reset" drops the correction. Returns (camera-to-projector homography, manual
  correction, message for the terminal or None), and saves them. With no calibration yet, the
  first correction starts from a guess (guessed_calibration), so the light can still be put on
  the board by hand when k fails."""
  if command == "projection_reset":
    if camera_to_projector is not None:
      save_calibration(camera_to_projector, size)
    return camera_to_projector, np.eye(3), "Manual projection correction dropped"
  if board is None:
    return camera_to_projector, manual, "Lock the board with b first"
  guess = guessed_calibration(frame_size, size) if camera_to_projector is None else None
  try:
    corrected = manual_correction(board, camera_to_projector if guess is None else guess,
                                  body.get("corners"))
  except (TypeError, ValueError):
    corrected = None
  if corrected is None:
    return camera_to_projector, manual, f"Ignored a bad projection correction: {body}"
  # Nothing is printed for an ordinary move, as a drag sends one many times a second.
  message = None
  if guess is not None:
    camera_to_projector = guess
    message = "Projector not calibrated: correcting the light from a guess (k replaces it)"
  save_calibration(camera_to_projector, size, corrected)
  return camera_to_projector, corrected, message


def projection_state(board, camera_to_projector, manual):
  """The manual correction as the web app draws it: the board's frame and where the light of
  each of its corners lands (top-down board pixels), which corners can be dragged, and how far
  (board pixels)."""
  if board is None:
    return None
  return {
    "outline": np.round(np.float64(board.layout.outline), 1).tolist(),
    "light": np.round(light_corners(board, camera_to_projector, manual), 1).tolist(),
    "handles": list(HANDLE_CORNERS),
    "max_shift": round(float(MAX_HANDLE_SHIFT * np.ptp(board.layout.outline, axis=0).max()), 1),
    "corrected": not np.allclose(manual, np.eye(3)),
  }


def snapshot(board, game, style, effect, last_roll, calibrated):
  """What the web app shows, as JSON-ready values."""
  return {
    "board": None if board is None else board_state(board, game),
    "players": [player.to_json() for player in game.players],
    "scores": game.scores,
    "colours": list(PLAYER_COLOURS),
    "styles": list(EFFECT_STYLES),
    "style": style,
    "effect": None if effect is None else "opening" if effect.style == "start" else effect.total,
    "last_roll": last_roll,
    "calibrated": calibrated,
    "started": game.started,
    "layout_choice": game.layout,
    "layout_choices": list(LAYOUT_CHOICES),
    "help": {"keys": Help.KEYS, "capture_keys": Help.CAPTURE_KEYS, "steps": Help.STEPS},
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
  # Calibrated with "k", and corrected by hand in the web app.
  camera_to_projector, manual = load_calibration(projector.size)
  if camera_to_projector is None:
    print("Projector not calibrated: press k with the projector on the table")

  dice = DiceTracker(dice_model, DEVICE)
  board = None  # locked from the web app or with "b"
  last_pieces = 0  # when the board's pieces were last read
  watch = None  # watches the locked board for hands, so the pieces are read only without them
  shown_roll = None  # (total, when it was rolled) while the roll window is up
  effect = None  # the roll effect playing on the projector
  style = EFFECT_STYLES[0]  # the roll effect's style, switched with "e"
  last_roll = None
  show_mask = False
  show_help = False  # the Help window, toggled with "?"
  game = Game.load()  # players, the layout choice and the longest road holder, from the last run
  web = WebApp()
  last_web = 0  # when the web app's snapshot was last updated
  key_commands = []  # commands from the b and g keys, carried out with the web app's next ones
  print(f"Web app: {web.url} (on this laptop: http://localhost:{web.server.server_port})")
  print("Press ? on any of the windows for help")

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
      elif not game.started:
        # Setup rolls (who goes first) aren't part of the game, so light nothing.
        print("Not played, as the game hasn't started")
      else:
        last_roll, shown_roll = sum(roll), (sum(roll), time.time())
        effect = roll_effect(sum(roll), board, style)
    if effect is not None and effect.done(time.time()):
      effect = None
    if watch is not None:
      watch.update(frame, time.time())
    if (board is not None and effect is None
        and time.time() - last_pieces >= PIECES_INTERVAL and watch.ready(time.time())):
      board.read_pieces(pieces_model, frame, DEVICE)
      watch.read()
      # In setup the pieces are read only for the board window and the robber. They don't count
      # until the game starts, as pieces on the board then aren't the game's yet.
      if game.started:
        game.update(board)
      last_pieces = time.time()
      # Redrawn only with each pieces reading, not every frame, as it is slow to draw.
      show(BOARD_WINDOW, board.view(frame), BOARD_DISPLAY_WIDTH)
      last_web = 0  # the web app shows the new reading straight away

    # The keys' commands are carried out here with the page's, so locking, unlocking and
    # starting the game each happen in one place, whichever asked for them.
    commands, key_commands = key_commands + list(web.commands()), []
    for command, body in commands:
      message = edit_game(command, body, board, game)
      if message is not None:
        print(message)
      elif command == "lock":
        if board is not None:
          print("The board is already locked: unlock it first")
        else:
          board = lock(frame, resource_model, number_model, dice, game)
          watch = None if board is None else BoardWatch(board, frame.shape)
          last_pieces = 0  # read the pieces straight away
      elif command == "unlock":
        if board is None:
          print("No board to unlock")
        else:
          # A started game stays started: the board is only being locked again, and its
          # pieces and scores are kept (Game.board_locked).
          board, effect, watch = None, None, None
          cv2.destroyWindow(BOARD_WINDOW)
          print("Board unlocked" + (": the game carries on once it is locked again"
                                    if game.started else ""))
      elif command == "start":
        message, animation = start_game(board, game)
        print(message)
        if animation is not None:
          effect = animation  # the game's opening, played as a roll effect is
      elif command == "roll":
        total = body.get("total")
        if board is None:
          print("Lock the board with b first")
        elif not game.started:
          print("Start the game before playing a roll")
        elif isinstance(total, int) and 2 <= total <= 12:
          print(f"Roll set in the web app: {total}")
          last_roll, shown_roll = total, (total, time.time())
          effect = roll_effect(total, board, style)
      elif command == "skip" and effect is not None:
        effect.skip()
      elif command == "style" and body.get("style") in EFFECT_STYLES:
        style = body["style"]
      elif command in ("projection", "projection_reset"):
        camera_to_projector, manual, message = adjust_projection(
          command, body, board, camera_to_projector, manual, projector.size, frame.shape[1::-1])
        if message is not None:
          print(message)
      last_web = 0  # show the change straight away
    if time.time() - last_web >= WEB_INTERVAL:
      state = snapshot(board, game, style, effect, last_roll, camera_to_projector is not None)
      state["projection"] = projection_state(board, camera_to_projector, manual)
      web.publish(state)
      last_web = time.time()

    view = frame.copy()  # annotations go on a copy, so the models always see a clean frame
    dice.draw(view)
    if watch is not None and watch.status != "still":
      cv2.putText(view, f"Board {watch.status}: pieces not read", (10, 130),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    show("iPhone Camera", view, CAMERA_DISPLAY_WIDTH)
    if shown_roll is not None:
      if board is not None and time.time() - shown_roll[1] < ROLL_SECONDS:
        show(ROLL_WINDOW, board.roll_view(frame, shown_roll[0]), BOARD_DISPLAY_WIDTH)
      else:
        cv2.destroyWindow(ROLL_WINDOW)
        shown_roll = None
    if show_mask:
      show(MASK_WINDOW, dice.color_mask, CAMERA_DISPLAY_WIDTH)
    projector.show(render(projector.size, camera_to_projector, board, effect, labels=game.labels(),
                          manual=manual))

    key = cv2.waitKey(1)
    Capture.handle_key(key, frame, board)  # capture
    if key in (ord("?"), ord("/")):  # "/" too, in case shift isn't passed through
      show_help = Help.toggle(show_help, web.url)
    elif key == ord("m"):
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
        # A fresh measurement replaces whatever the manual correction was making up for.
        camera_to_projector, manual = homography, np.eye(3)
        save_calibration(homography, projector.size)
        print(f"Projector calibrated from {used} markers (mean error {error:.1f} projector pixels)")
    elif key == ord("a"):
      if board is None or camera_to_projector is None or effect is not None:
        print("Calibrate (k) and lock the board (b) first, and wait for any roll effect to end")
      else:
        # Measured with the labels off, as light on the table round the board would be taken
        # for light that missed it.
        lit = capture(camera, projector, render(projector.size, camera_to_projector, board,
                                                manual=manual))
        # Measured with the manual correction on, so the aligned calibration takes it in and the
        # correction is dropped: Reset in the web app then goes back to the aligned light.
        homography, error = align_light(np.uint8(lit), manual @ camera_to_projector, board)
        if homography is None:
          print("Couldn't see where the light lands: dim the room and clear the table round the board")
        elif error <= LIGHT_TOLERANCE:
          print(f"The light is already on the board (within {error:.0f} camera px)")
        else:
          camera_to_projector, manual = homography, np.eye(3)
          save_calibration(homography, projector.size)
          print(f"Light aligned to the board (it was up to {error:.0f} camera px off). "
                "Press a again to check it")
    elif key == ord("b"):
      key_commands.append(("unlock" if board is not None else "lock", {}))
    elif key == ord("g"):
      key_commands.append(("start", {}))
    elif key == ord("q"):
      break

  web.close()
  camera.release()
  cv2.destroyAllWindows()


if __name__ == "__main__":
  main()
