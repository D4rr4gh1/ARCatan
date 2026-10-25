"""Plays the roll effects, the game's opening and the player labels over a saved camera frame,
without the camera or projector, with the web app running as in the main loop.

The frame's board is locked, the game started (there is no setup step, as the frame's board is
fixed) and its pieces read and scored as in the main loop, then the projector's look is shown
on the top-down board as if projected: the board looks as bright as the light landing on it, so
dark parts of an effect leave it dim. The view takes in the table round the board, where
players set in the web app appear as labels, scored from the frame's pieces.

  python PreviewEffects.py [frame.jpg]   (defaults to the newest frame in captures/frames)

Keys: 2-9 roll that number, 0 rolls 10, - rolls 11, = rolls 12, r a random roll,
g the game's opening, e switch style, space skip, q quit.
"""
import glob
import os
import random
import sys
import time
import cv2
import numpy as np
from ultralytics import YOLO
from BoardDetection import CANVAS_SIZE, lock_board
from CameraVision import (DEVICE, EFFECT_STYLES, MODELS_DIR, edit_game, roll_effect, snapshot,
                          start_game)
from Effects import TABLE_MARGIN, label_canvas, normal_canvas, table_to_board
from Game import Game
from WebApp import WebApp
from StartEffect import start_effect

WINDOW = "Effect preview"
WINDOW_SIZE = 800
AMBIENT = 0.15  # how bright the board looks with no light on it, as in a dim room
ROLL_KEYS = {**{ord(str(n)): n for n in range(2, 10)}, ord("0"): 10, ord("-"): 11, ord("="): 12}


def main():
  frames = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "captures", "frames", "*.jpg")))
  path = sys.argv[1] if len(sys.argv) > 1 else (frames[-1] if frames else None)
  if path is None:
    sys.exit("No frame given and none in captures/frames")
  frame = cv2.imread(path)
  print(f"Locking the board in {path} ...")
  board = lock_board(frame, YOLO(os.path.join(MODELS_DIR, "resourceClassifier.pt")),
                     YOLO(os.path.join(MODELS_DIR, "tileNumbers.pt")), DEVICE)
  if board is None:
    sys.exit("No board found in that frame")
  board.read_pieces(YOLO(os.path.join(MODELS_DIR, "gamePieces.pt")), frame, DEVICE)
  print(f"Board locked ({board.layout.name}), {len(board.pieces)} pieces read, "
        f"robber on hex {board.robber_hex()}")
  game = Game.load()
  game.board_locked(board)
  print(start_game(board, game)[0])
  for _ in range(3):  # the same reading three times over, so its pieces count as confirmed
    game.update(board)
  web = WebApp()
  print(f"Web app: {web.url} (on this laptop: http://localhost:{web.server.server_port})")
  print(__doc__.split("Keys: ")[1])

  # The frame warped onto the table canvas: the board with the table round it.
  table = CANVAS_SIZE + 2 * TABLE_MARGIN
  flat = np.float32(cv2.warpPerspective(frame, np.linalg.inv(table_to_board()) @ board.homography,
                                        (table, table))) / 255
  board_area = (slice(TABLE_MARGIN, TABLE_MARGIN + CANVAS_SIZE),) * 2
  normal = normal_canvas(board)
  style, effect, last_roll = EFFECT_STYLES[0], None, None
  labels, shown_labels = None, None
  while True:
    now = time.time()
    if effect is not None and effect.done(now):
      effect = None
    for command, body in web.commands():
      message = edit_game(command, body, board, game)
      if message is not None:
        print(message)
        normal = normal_canvas(board)  # the robber may have moved
      elif command == "roll" and isinstance(body.get("total"), int) and 2 <= body["total"] <= 12:
        last_roll = body["total"]
        effect = roll_effect(last_roll, board, style)
        normal = normal_canvas(board)  # a 7 lights the robber's hex
      elif command == "skip" and effect is not None:
        effect.skip()
      elif command == "style" and body.get("style") in EFFECT_STYLES:
        style = body["style"]
    web.publish(snapshot(board, game, style, effect, last_roll, True))
    if labels != game.labels():
      labels = game.labels()
      shown_labels = label_canvas(board, labels)
    light = shown_labels.copy()
    light[board_area] = cv2.max(light[board_area], normal if effect is None else effect.frame(now))
    lit = flat * (AMBIENT + (1 - AMBIENT) * np.float32(light) / 255)
    view = cv2.resize(np.uint8(np.clip(lit * 255, 0, 255)), (WINDOW_SIZE, WINDOW_SIZE))
    label = f"{style}" + ("" if effect is None else
                          "  game start" if effect.style == "start" else f"  rolled {effect.total}")
    cv2.putText(view, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow(WINDOW, view)

    key = cv2.waitKey(15)
    total = ROLL_KEYS.get(key)
    if key == ord("r"):
      total = random.randint(1, 6) + random.randint(1, 6)
    if total is not None:
      last_roll = total
      effect = roll_effect(total, board, style)
      normal = normal_canvas(board)  # a 7 lights the robber's hex
    elif key == ord("g"):
      effect = start_effect(board)
    elif key == ord(" ") and effect is not None:
      effect.skip()
    elif key == ord("e"):
      style = EFFECT_STYLES[(EFFECT_STYLES.index(style) + 1) % len(EFFECT_STYLES)]
    elif key == ord("q"):
      break
  web.close()
  cv2.destroyAllWindows()


if __name__ == "__main__":
  main()
