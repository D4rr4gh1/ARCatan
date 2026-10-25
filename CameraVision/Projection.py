"""Drives the projector: its window, the camera-to-projector calibration, and what it shows.

Everything is drawn in projector pixels. The calibration maps camera pixels to projector
pixels, and a locked board maps camera pixels to its top-down view, so anything placed on
the top-down board (a hex, a slot) can be drawn where it really is on the table. Where the
calibration is off, the light can be corrected by hand from the web app: a manual correction
in projector pixels, applied after the calibration and saved with it.
"""
import json
import os
import time
import cv2
import numpy as np
from Effects import BOARD_MARGIN, NORMAL_LIGHT, label_canvas, normal_canvas, table_to_board

PROJECTOR_SIZE = (1280, 720)  # the projector's resolution, (width, height)
# Top-left corner of the projector's display on the desktop, e.g. (2560, 0) for a projector
# arranged to the right of the laptop screen. None shows a preview window instead, for working
# without a projector.
PROJECTOR_ORIGIN = (-1280, 0)  # the CF329-XC projector, arranged to the left of the laptop screen
PREVIEW_WIDTH = 960  # width of the preview window
WINDOW = "Projector"
CALIBRATION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")

# Calibration pattern: a grid of ArUco markers on white, each found by its id in the camera.
MARKER_DICTIONARY = cv2.aruco.DICT_4X4_50
# More, smaller markers keep the fit accurate when the projector is off to the side: then much
# of its image falls outside the camera's view, and 6 x 4 markers left too few to fit well.
# The marker dictionary has 50 markers, so the grid can't hold more.
MARKER_GRID = (8, 5)    # markers across and down
MARKER_SIZE = 0.12      # side of a marker, as a fraction of the projector's height
CALIBRATION_SETTLE = 1.0   # seconds to wait after changing the image, for the camera to catch up
CALIBRATION_FRAMES = 5     # camera frames averaged for each image, to cut camera noise
CALIBRATION_ROUNDS = 2     # times the pattern and its inverse are shown; their markers are pooled
MIN_MARKERS = 4            # fewest different markers needed for a fit
# With a board in view, only markers within this many board radii of its centre are used. The
# projector's image can spill past the table onto chairs, floor and walls, and markers there
# aren't on the table's plane, so they would pull the fit off the board.
CALIBRATION_REACH = 2.5
# What the calibration saw last time, with the markers it found outlined, for checking failures.
CALIBRATION_VIEW_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures",
                                     "calibration_view.jpg")

# Aligning the light (align_light) finds the lit board against the dark table around it.
LIGHT_SEARCH = 0.35      # how far round the board the lit area is looked for, in board widths
MIN_LIGHT_CONTRAST = 40  # lit table must be at least this much brighter than unlit table
MAX_LIGHT_ERROR = 0.1    # largest believable misplacement of a corner, in board widths
# Errors below this (camera pixels) are left alone: it is about how precisely the lit corners can
# be measured, and correcting less than that only moves the light about.
LIGHT_TOLERANCE = 6

# Correcting the light by hand (manual_correction), from the web app: the light of four of the
# frame's corners is dragged into place. These are the corners at 60, 120, 240 and 300 degrees
# (the frame's corners run clockwise from 0 degrees), the four that span the widest quad of the
# six, so a small drag makes the smallest change to the rest of the board.
HANDLE_CORNERS = (1, 2, 4, 5)
MAX_HANDLE_SHIFT = 0.5  # furthest a corner's light may be dragged from the corner, in board widths


class Projector:
  """The projector's window: full screen on the projector's display, or a preview window."""

  def __init__(self, size=PROJECTOR_SIZE, origin=PROJECTOR_ORIGIN):
    self.size = size
    self.shown = None  # the image on screen, so an unchanged one isn't drawn again
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    # macOS ignores moving a window that hasn't been drawn yet (it then went full screen on the
    # laptop), so draw it first, move it onto the projector's display, then make it full screen.
    cv2.imshow(WINDOW, np.full((size[1], size[0], 3), NORMAL_LIGHT, np.uint8))
    cv2.waitKey(100)
    if origin is None:
      cv2.resizeWindow(WINDOW, PREVIEW_WIDTH, PREVIEW_WIDTH * size[1] // size[0])
    else:
      cv2.moveWindow(WINDOW, *origin)
      cv2.waitKey(100)
      cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
      cv2.waitKey(100)

  def show(self, image):
    """Draws the image, unless it is already on screen: drawing a full-screen window takes
    about 15 ms, and the image only changes when the board is locked or an effect plays."""
    if image is self.shown or (self.shown is not None and np.array_equal(image, self.shown)):
      return
    cv2.imshow(WINDOW, image)
    self.shown = image


def marker_pattern(size):
  """The calibration image, and the projector pixel corners of each marker by id."""
  width, height = size
  image = np.full((height, width), 255, np.uint8)
  dictionary = cv2.aruco.getPredefinedDictionary(MARKER_DICTIONARY)
  side = int(MARKER_SIZE * height)
  columns, rows = MARKER_GRID
  corners = {}
  for row in range(rows):
    for column in range(columns):
      marker_id = row * columns + column
      # Spread the markers evenly, keeping a white border round each so it can be found.
      x = int((column + 0.5) * width / columns - side / 2)
      y = int((row + 0.5) * height / rows - side / 2)
      image[y:y + side, x:x + side] = cv2.aruco.generateImageMarker(dictionary, marker_id, side)
      corners[marker_id] = np.float32([[x, y], [x + side, y], [x + side, y + side], [x, y + side]])
  return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), corners


def find_markers(frame):
  """The camera pixel corners of each marker found in a frame (colour or grey), by id."""
  # Tuned on a real calibration view: the projector's angle stretches markers about 2:1 and
  # they fill many pixels, which the defaults handle badly (they found 1 marker of the 8 these
  # settings find, with none rejected by the fit).
  parameters = cv2.aruco.DetectorParameters()
  parameters.polygonalApproxAccuracyRate = 0.05  # looser outline fit, for stretched markers
  parameters.adaptiveThreshWinSizeMax = 63       # threshold windows big enough for large markers
  parameters.adaptiveThreshWinSizeStep = 6
  parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
  detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(MARKER_DICTIONARY), parameters)
  grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
  corners, ids, _ = detector.detectMarkers(grey)
  if ids is None:
    return {}
  return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


def fit_calibration(found, projected):
  """The camera-to-projector homography from markers found in camera frames (a list of
  {id: corners}) and where they were projected ({id: corners}). Returns (homography, mean
  error in projector pixels), or (None, None) if there weren't enough markers."""
  camera, projector, ids = [], [], set()
  for markers in found:
    for marker_id, corners in markers.items():
      if marker_id in projected:
        camera += list(corners)
        projector += list(projected[marker_id])
        ids.add(marker_id)
  if len(ids) < MIN_MARKERS:
    return None, None
  camera, projector = np.float32(camera), np.float32(projector)
  homography, _ = cv2.findHomography(camera, projector, cv2.RANSAC, 5.0)
  if homography is None:
    return None, None
  error = np.linalg.norm(cv2.perspectiveTransform(camera[None], homography)[0] - projector, axis=1)
  return homography, float(error.mean())


def capture(camera, projector, image):
  """Shows an image on the projector and returns the average of the next few camera frames,
  once the camera has caught up."""
  projector.show(image)
  start, frames = time.time(), []
  while len(frames) < CALIBRATION_FRAMES:
    cv2.waitKey(1)  # lets the window draw the image
    ok, frame = camera.read()
    if ok and time.time() - start >= CALIBRATION_SETTLE:
      frames.append(frame.astype(np.float32))
  return np.mean(frames, axis=0)


def projected_light(lit, unlit):
  """The light the projector adds, as a grey image: the frame under the pattern against the
  frame under its inverse. Room light and the table's own colours and grain are the same in
  both, so they cancel, and the markers come out at full contrast on any surface: bright where
  the pattern is white, dark where it is black, mid-grey where the projector doesn't reach."""
  lit, unlit = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (lit, unlit))
  contrast = (lit - unlit) / (lit + unlit + 10)  # -1 to 1, whatever the surface's brightness
  # With the room lights on the projector adds little, so the contrast is small: stretch it so
  # the strongest projected light reaches full black and white.
  contrast /= max(np.percentile(np.abs(contrast), 99), 0.01)
  return np.uint8(np.clip(128 + 127 * contrast, 0, 255))


def calibrate(camera, projector, board_corners=None):
  """Projects the marker pattern and its inverse, and finds the markers in the light the
  projector adds. Blocks for a few seconds. If `board_corners` (camera pixels) are given,
  only markers on the table around the board are used. Saves what it saw to
  CALIBRATION_VIEW_FILE. Returns (homography, mean error in projector pixels, markers used);
  the homography and error are None if too few markers were seen."""
  pattern, projected = marker_pattern(projector.size)
  found = []
  for _ in range(CALIBRATION_ROUNDS):
    lit = capture(camera, projector, pattern)
    view = projected_light(lit, capture(camera, projector, 255 - pattern))
    found.append(find_markers(view))
  projector.show(np.full_like(pattern, 255))

  if board_corners is not None:
    centre = board_corners.mean(axis=0)
    reach = CALIBRATION_REACH * np.linalg.norm(board_corners - centre, axis=1).max()
    found = [{i: c for i, c in markers.items() if np.linalg.norm(c.mean(axis=0) - centre) <= reach}
             for markers in found]
  used = set().union(*found)

  # Save the view with the markers that were used outlined, to see why a calibration failed.
  saved = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
  for marker_id, corners in found[-1].items():
    cv2.polylines(saved, [np.int32(corners)], True, (0, 255, 0), 3)
  if board_corners is not None:
    cv2.circle(saved, np.int32(centre), int(reach), (0, 255, 255), 3)
  os.makedirs(os.path.dirname(CALIBRATION_VIEW_FILE), exist_ok=True)
  cv2.imwrite(CALIBRATION_VIEW_FILE, saved)

  homography, error = fit_calibration(found, projected)
  return homography, error, len(used)


def save_calibration(homography, size, manual=None, path=CALIBRATION_FILE):
  """Saves the camera-to-projector homography with the manual correction on top of it (see
  manual_correction), if there is one."""
  saved = {"projector_size": list(size), "camera_to_projector": homography.tolist()}
  if manual is not None and not np.allclose(manual, np.eye(3)):
    saved["manual_correction"] = manual.tolist()
  with open(path, "w") as f:
    json.dump(saved, f)


def load_calibration(size, path=CALIBRATION_FILE):
  """The saved (camera-to-projector homography, manual correction), or (None, identity) if there
  is no calibration for this projector size. The correction is the identity if there is none."""
  try:
    with open(path) as f:
      saved = json.load(f)
  except (OSError, ValueError):
    return None, np.eye(3)
  if tuple(saved["projector_size"]) != tuple(size):
    return None, np.eye(3)
  return (np.float64(saved["camera_to_projector"]),
          np.float64(saved.get("manual_correction", np.eye(3))))


def guessed_calibration(frame_size, size):
  """A stand-in camera-to-projector homography for correcting the light by hand when `k` has
  never worked: it assumes the projector's image covers the camera's view, the same way round.
  That holds roughly for a camera and projector side by side over the table, and it puts the
  board's light inside the projector's image wherever the board is in the camera's view, so
  the light is somewhere on the table to be dragged into place. `frame_size` is the camera's
  (width, height)."""
  return np.float64([[size[0] / frame_size[0], 0, 0], [0, size[1] / frame_size[1], 0], [0, 0, 1]])


def light_corners(board, camera_to_projector, manual):
  """Where the light of each of the board's frame corners lands on the table, in top-down board
  pixels, assuming the calibration is right and the manual correction is all that moves it.
  This is what the web app draws and drags."""
  outline = np.float64(board.layout.outline)
  if camera_to_projector is None:
    return outline
  to_projector = camera_to_projector @ np.linalg.inv(board.homography)
  board_moved = np.linalg.inv(to_projector) @ manual @ to_projector
  return cv2.perspectiveTransform(outline[None], board_moved)[0]


def manual_correction(board, camera_to_projector, corners):
  """The manual correction that moves the light of the frame corners HANDLE_CORNERS to
  `corners` (top-down board pixels, in that order), or None if they don't make a believable
  board: crossed over, turned inside out, or dragged further than MAX_HANDLE_SHIFT.

  The user drags the light on the top-down board, but the correction is kept in projector
  pixels, as a homography applied after camera_to_projector: it corrects the projector's
  mapping, not the board, so it stays right when the board is unlocked and locked again,
  and even with no board locked. Four corners fix a homography exactly, so each handle stays
  where it is dropped; six would over-fit, and dragging one would pull the others."""
  outline = np.float32(board.layout.outline)[list(HANDLE_CORNERS)]
  corners = np.float32(corners)
  if corners.shape != (4, 2) or not np.isfinite(corners).all():
    return None
  width = np.ptp(np.float32(board.layout.outline), axis=0).max()
  if (np.linalg.norm(corners - outline, axis=1).max() > MAX_HANDLE_SHIFT * width
      or not cv2.isContourConvex(corners)
      or np.sign(cv2.contourArea(corners, True)) != np.sign(cv2.contourArea(outline, True))):
    return None
  board_moved = cv2.getPerspectiveTransform(outline, corners)
  to_projector = camera_to_projector @ np.linalg.inv(board.homography)
  # Drawing board point p where board point board_moved(p) would have been drawn puts its light
  # there; in projector pixels that is the same move whatever the board.
  manual = to_projector @ board_moved @ np.linalg.inv(to_projector)
  return manual / manual[2, 2]


def find_light(frame, intended):
  """Where the projected board light actually lands: the 6 corners of the lit area in a camera
  frame, in the same order as `intended` (where the light was meant to land), or None if the
  lit area can't be told from the table around it."""
  size = np.sqrt(cv2.contourArea(np.float32(intended)))  # the board's width, roughly
  board = np.zeros(frame.shape[:2], np.uint8)
  cv2.fillPoly(board, [np.int32(intended)], 255)
  reach = cv2.dilate(board, np.ones((int(LIGHT_SEARCH * size) | 1,) * 2, np.uint8))
  ring = (reach > 0) & (board == 0)
  brightness = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2]
  threshold, _ = cv2.threshold(brightness[ring].reshape(-1, 1), 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
  lit_table, dark_table = brightness[ring & (brightness > threshold)], brightness[ring & (brightness <= threshold)]
  if len(lit_table) == 0 or len(dark_table) == 0 or np.median(lit_table) - np.median(dark_table) < MIN_LIGHT_CONTRAST:
    return None  # room too bright, or no light past the board to compare
  # The lit area by brightness alone, board included, so light falling short of the frame shows
  # too. Only its outline matters, so dark tiles inside it are closed over.
  lit = ((brightness > threshold) & (reach > 0)).astype(np.uint8) * 255
  lit = cv2.morphologyEx(lit, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
  hull = cv2.convexHull(max(cv2.findContours(lit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                            key=cv2.contourArea))
  for epsilon in np.arange(0.005, 0.1, 0.0025):
    corners = cv2.approxPolyDP(hull, epsilon * cv2.arcLength(hull, True), True)
    if len(corners) <= 6:
      break
  if len(corners) != 6:
    return None
  corners = corners.reshape(6, 2).astype(np.float32)
  landed = np.float32([corners[np.argmin(np.linalg.norm(corners - c, axis=1))] for c in intended])
  if (len({tuple(c) for c in landed}) != 6
      or np.linalg.norm(landed - intended, axis=1).max() > MAX_LIGHT_ERROR * size):
    return None  # corners paired up wrongly, or something bright beside the board
  return landed


def align_light(frame, camera_to_projector, board):
  """Corrects the calibration where it matters most, at the board, from where the board light
  actually lands in a camera frame. Calibration from the markers was off by up to about 20
  camera pixels at the board's corners, enough to spill light onto the table; one alignment
  brought simulated errors like that down to 2 to 10 pixels. Returns (camera-to-projector
  homography, worst corner error measured, in camera pixels): the homography is unchanged if
  the error is within LIGHT_TOLERANCE, and None if the lit board couldn't be measured."""
  centre = board.layout.outline.mean(axis=0)
  outline = centre + BOARD_MARGIN * (board.layout.outline - centre)
  intended = cv2.perspectiveTransform(np.float32([outline]), np.linalg.inv(board.homography))[0]
  landed = find_light(frame, intended)
  if landed is None:
    return None, None
  # Drawing at camera point x lights the table at landed_from_intended(x), so drawing through
  # its inverse first puts the light where it was meant to go.
  error = float(np.linalg.norm(landed - intended, axis=1).max())
  if error <= LIGHT_TOLERANCE:
    return camera_to_projector, error
  landed_from_intended, _ = cv2.findHomography(intended, landed)
  return camera_to_projector @ np.linalg.inv(landed_from_intended), error


def render(size, camera_to_projector, board, effect=None, now=None, labels=(), manual=None):
  """What the projector shows. Until the projector is calibrated and the board locked, the
  whole image is white light, so the camera can see the table and find the board. After that
  only the board is lit (Effects.normal_canvas) and the roll effect plays on it, with the
  players' `labels` lit on the table round it, effect or not. A `manual` correction
  (manual_correction) moves all of it, labels included, so they keep their place by the board."""
  width, height = size
  if camera_to_projector is None or board is None:
    # Kept rather than filled again: filling it took about 3 ms a frame, and returning the same
    # image lets Projector.show skip comparing it.
    return kept("white", size, lambda: np.full((height, width, 3), NORMAL_LIGHT, np.uint8))
  if manual is not None:
    camera_to_projector = manual @ camera_to_projector
  # Top-down board pixels -> camera pixels -> projector pixels.
  board_to_projector = camera_to_projector @ np.linalg.inv(board.homography)
  view = (id(board), size, camera_to_projector.tobytes())
  # The labels and the normal look change rarely, so they are kept rather than warped again
  # every frame.
  table_to_projector = board_to_projector @ table_to_board()
  shown_labels = kept("labels", view + (tuple(labels),), lambda: cv2.warpPerspective(
    label_canvas(board, labels, table_to_projector), table_to_projector, (width, height)))
  now = time.time() if now is None else now
  if effect is not None and not effect.done(now):
    return cv2.max(cv2.warpPerspective(effect.frame(now), board_to_projector, (width, height)),
                   shown_labels)
  key = view + (board.robber_hex(), board.marked_robber(), tuple(labels))
  return kept("normal", key, lambda: cv2.max(
    cv2.warpPerspective(normal_canvas(board), board_to_projector, (width, height)), shown_labels))


_kept = {}  # name -> (key, image) for kept()


def kept(name, key, make):
  """The image last made under `name`, made again with make() only when `key` changes."""
  if name not in _kept or _kept[name][0] != key:
    _kept[name] = (key, make())
  return _kept[name][1]
