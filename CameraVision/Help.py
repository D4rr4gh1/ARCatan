"""What the program can do and how to drive it, shown in a Help window on the laptop (? toggles
it) and in the web app's Help section. The keys are listed once here, so the two can't drift
apart: CameraVision.py's snapshot sends them to the web app.
"""
import cv2
import numpy as np

WINDOW = "Help"
# The main loop's keys, pressed on any of its windows: (key, what it does).
KEYS = [
  ("b", "Lock or unlock the board (reads its tiles and numbers)"),
  ("g", "Start the game once the setup is checked (plays the opening)"),
  ("k", "Calibrate the projector (it must light the table)"),
  ("a", "Align the projector's light to the locked board"),
  ("c", "Lock or unlock the dice tray's size"),
  ("r", "Play a test roll"),
  ("e", "Switch the roll effect's style"),
  ("space", "Skip the effect playing"),
  ("m", "Show or hide the tray colour sliders"),
  ("?", "Show or hide this help"),
  ("q", "Quit"),
]
# Keys for building datasets, while Capture.py is still in (see issue #10).
CAPTURE_KEYS = [
  ("s", "Save the whole camera frame"),
  ("p", "Save the top-down board (board locked)"),
  ("h", "Save the hex and token crops (board locked)"),
]
# How a game goes, in order.
STEPS = [
  "Calibrate the projector (k) with nothing on the table but the board.",
  "Choose the layout and lock the board, in the web app or with b.",
  "Check the tiles and set the players and their seats in the web app.",
  "Start the game in the web app (or g): the opening plays.",
  "Roll in the tray: once the dice settle, the roll's effect plays and scores update.",
  "Fix anything misread in the web app: Edit board, or play the right roll.",
]

BACKGROUND = (38, 30, 26)
TITLE = (61, 179, 242)  # the web app's accent yellow
TEXT = (236, 233, 232)
MUTED = (160, 144, 139)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def help_image(web_address):
  """The Help window's picture: the steps of a game, the keys, and the web app's address."""
  lines = [("AR Catan: help", TITLE, 0.9, 2, 0), ("", TEXT, 0.5, 1, 0)]
  lines.append(("A game, in order", MUTED, 0.55, 1, 0))
  lines += [(f"{n}. {step}", TEXT, 0.5, 1, 0) for n, step in enumerate(STEPS, 1)]
  lines.append(("", TEXT, 0.5, 1, 0))
  lines.append(("Keys (press them on any of the program's windows)", MUTED, 0.55, 1, 0))
  lines += [(f"{key}|{action}", TEXT, 0.5, 1, 1) for key, action in KEYS]
  lines.append(("", TEXT, 0.5, 1, 0))
  lines.append(("Keys for building datasets (temporary)", MUTED, 0.55, 1, 0))
  lines += [(f"{key}|{action}", TEXT, 0.5, 1, 1) for key, action in CAPTURE_KEYS]
  lines.append(("", TEXT, 0.5, 1, 0))
  lines.append(("Web app: players, corrections, rolls by hand, effect style, projection", MUTED,
                0.55, 1, 0))
  lines.append((web_address, TITLE, 0.6, 1, 0))

  step, margin = 26, 24
  image = np.full((margin * 2 + step * len(lines), 760, 3), BACKGROUND, np.uint8)
  y = margin + 14
  for text, colour, scale, thickness, is_key in lines:
    if is_key:
      key, action = text.split("|", 1)
      cv2.putText(image, key, (margin, y), FONT, scale, TITLE, 2, cv2.LINE_AA)
      cv2.putText(image, action, (margin + 90, y), FONT, scale, colour, thickness, cv2.LINE_AA)
    elif text:
      cv2.putText(image, text, (margin, y), FONT, scale, colour, thickness, cv2.LINE_AA)
    y += step
  return image


def toggle(shown, web_address):
  """Shows the Help window if it wasn't shown, else closes it. Returns whether it is shown."""
  if shown:
    cv2.destroyWindow(WINDOW)
  else:
    cv2.imshow(WINDOW, help_image(web_address))
  return not shown
