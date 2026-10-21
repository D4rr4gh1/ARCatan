import os
import time
from collections import deque
import cv2
import numpy as np
import torch
import cvzone.Utils
from ultralytics import YOLO
from LatestFrame import LatestFrame
from BoardDetection import (HEX_CROP, TOKEN_CROP, find_board, rectify_board, warp_board,
                            fit_lattice, crop_hexes, read_numbers, draw_lattice)

# TEMPORARY: image capture for annotation. Press "s" to save the whole camera frame,
# or "t" to save only the tray crop the model sees. With the board locked, "h" saves hex and
# token crops, "p" saves the top-down board for the pieces model, and "a" toggles saving
# the top-down board automatically every time it changes and settles.
CAPTURE_DIR = "captures"
os.makedirs(CAPTURE_DIR, exist_ok=True)

# Tray floor colour range in OpenCV HSV (H: 0-179, S and V: 0-255). Tune with the "m" sliders.
TRAY_LOWER = [86, 100, 15]
TRAY_UPPER = [106, 255, 185]
MIN_TRAY_AREA = 0.002  # smallest accepted floor, as a fraction of the frame
EDGE_MARGIN = 5     # pixels trimmed from the floor edge to exclude walls and rim
CROP_PADDING = 30     # extra pixels around the floor when cropping for the model
STABLE_FRAMES = 10    # consecutive identical two-dice readings needed to confirm a roll
HEX_MIN_SIDES = 5     # accepted corner count of the simplified outline; the floor is
HEX_MAX_SIDES = 7     # a hexagon, but perspective and noise can add or merge corners
BOARD_AVERAGE_FRAMES = 10  # top-down frames averaged for "p" captures, to remove camera noise
# TEMPORARY: auto-capture ("a"). Boards are compared at a small size so camera noise is ignored.
AUTO_SIZE = 250             # side of the small grey board used for comparisons
AUTO_PIXEL_DIFF = 30        # a small-board pixel this much brighter/darker counts as changed
AUTO_STILL_PIXELS = 10      # at most this many changed pixels over AUTO_COMPARE_SECONDS = still
AUTO_CHANGED_PIXELS = 15    # at least this many changed pixels since the last save = new layout
AUTO_COMPARE_SECONDS = 0.5  # still means "same as half a second ago", so slow hand movement counts
AUTO_STILL_SECONDS = 2.5    # the board must stay still this long before saving
AUTO_COOLDOWN_SECONDS = 4   # minimum time between saves, so a hand leaving can't cause a repeat
SIZE_TOLERANCE = 0.3  # once locked, a blob must be within this fraction of the locked area
MASK_WINDOW = "Tray colour mask"


def open_mask_tuner():
  cv2.namedWindow(MASK_WINDOW)
  for i, name in enumerate(["H", "S", "V"]):
    limit = 179 if name == "H" else 255
    cv2.createTrackbar(f"{name} min", MASK_WINDOW, TRAY_LOWER[i], limit,
                       lambda value, i=i: TRAY_LOWER.__setitem__(i, value))
    cv2.createTrackbar(f"{name} max", MASK_WINDOW, TRAY_UPPER[i], limit,
                       lambda value, i=i: TRAY_UPPER.__setitem__(i, value))


def find_tray_floor(frame, locked_area=None, last_center=None):
  hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
  color_mask = cv2.inRange(hsv, np.array(TRAY_LOWER), np.array(TRAY_UPPER))
  color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

  contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  frame_area = frame.shape[0] * frame.shape[1]

  # Largest blue blob whose simplified outline is roughly hexagonal. The hull also
  # fills the gaps that dice leave in the colour mask. Once the tray size is locked,
  # blobs of a different size (the board) are skipped and the one nearest where the
  # tray was last seen wins. `debug` explains why the largest blob was rejected
  # (TEMPORARY, for tuning).
  best_hull, debug = None, "no blue blob"
  best_distance = None
  for contour in sorted(contours, key=cv2.contourArea, reverse=True):
    area = cv2.contourArea(contour)
    if area < MIN_TRAY_AREA * frame_area:
      if best_hull is None and debug == "no blue blob":
        debug = f"blob only {area / frame_area:.1%} of frame (need {MIN_TRAY_AREA:.0%})"
      break
    hull = cv2.convexHull(contour)
    corners = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
    if HEX_MIN_SIDES <= len(corners) <= HEX_MAX_SIDES:
      if locked_area is None:
        best_hull = hull
        break
      if abs(cv2.contourArea(hull) / locked_area - 1) > SIZE_TOLERANCE:
        debug = "no blob matches the locked tray size"
        continue
      moments = cv2.moments(hull)
      center = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
      distance = 0 if last_center is None else np.hypot(center[0] - last_center[0],
                                                       center[1] - last_center[1])
      if best_distance is None or distance < best_distance:
        best_hull, best_distance = hull, distance
      continue
    if debug == "no blue blob":
      debug = f"blob {area / frame_area:.0%} has {len(corners)} corners (need {HEX_MIN_SIDES}-{HEX_MAX_SIDES})"

  if best_hull is None:
    return None, color_mask, debug, None

  floor = np.zeros(color_mask.shape, np.uint8)
  cv2.fillPoly(floor, [best_hull], 255)
  floor = cv2.erode(floor, np.ones((EDGE_MARGIN, EDGE_MARGIN), np.uint8))
  return floor, color_mask, debug, best_hull

def save_board_capture(boards):
  """TEMPORARY: saves the average of the recent top-down frames for the pieces dataset.
  Averaging removes camera noise, so small pieces have cleaner edges."""
  flat = np.mean(boards, axis=0).astype(np.uint8)
  os.makedirs(os.path.join(CAPTURE_DIR, "board"), exist_ok=True)
  path = os.path.join(CAPTURE_DIR, "board", f"board_{int(time.time() * 1000)}.jpg")
  cv2.imwrite(path, flat)
  print(f"Saved {path} (average of {len(boards)} frames)")


def changed_pixels(a, b):
  """How many pixels differ clearly between two small boards."""
  return int(np.count_nonzero(cv2.absdiff(a, b) > AUTO_PIXEL_DIFF))


# Ultralytics defaults to the CPU on a Mac; the GPU (mps) is about 4x faster per frame.
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

diceModel = YOLO("models/diceDetection.pt")
tileNumbers = YOLO("models/tileNumbers.pt")

# Index 0 for iPhone camera (or 1 for built-in webcam)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
  print("Cannot open camera")
  exit()
camera = LatestFrame(cap)

show_mask = False
locked_area = None    # tray size locked with "c"; the tray is then tracked by size
last_floor = None     # last floor the tracker found, held while the tray is lost
last_center = None
board_homography = None  # board locked with "b"; it never moves, so it is found once
board_numbers = None     # number token readings per hex, read once when the board is locked
board_warp = None        # lattice correction from fit_lattice, so hexes sit on the real tiles
recent_boards = deque(maxlen=BOARD_AVERAGE_FRAMES)  # latest top-down frames, for averaging
auto_capture = False   # TEMPORARY: save the board each time it changes and then settles
recent_small = deque()  # (time, small grey board) over the last AUTO_COMPARE_SECONDS, for stillness
saved_small = None     # small grey board at the last save, to tell when the layout changed
still_since = None     # when the board last became still, None while it is moving
last_save = 0
recent_readings = deque(maxlen=STABLE_FRAMES)
confirmed = None  # last roll that stayed identical for STABLE_FRAMES frames

while True:
  ret, frame = camera.read()
  if not ret:
    print("Can't receive frame. Exiting ...")
    break

  raw_frame = frame.copy()  # TEMPORARY: clean copy for capture
  floor, color_mask, debug, hull = find_tray_floor(frame, locked_area, last_center)
  if locked_area is not None:
    if floor is not None:
      last_floor = floor
      moments = cv2.moments(hull)
      last_center = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
    else:
      floor = last_floor  # tray lost (hand, glare): hold its last position

  # Run the model on the tray region only, so the dice fill more of its input.
  results, x0, y0, crop = [], 0, 0, None
  if floor is not None and floor.any():
    x, y, w, h = cv2.boundingRect(floor)
    x0, y0 = max(x - CROP_PADDING, 0), max(y - CROP_PADDING, 0)
    x1c = min(x + w + CROP_PADDING, frame.shape[1])
    y1c = min(y + h + CROP_PADDING, frame.shape[0])
    cv2.rectangle(frame, (x0, y0), (x1c, y1c), (0, 255, 255), 1)
    crop = raw_frame[y0:y1c, x0:x1c]
    results = diceModel(crop, verbose=False, device=DEVICE)

  values = []
  raw_count = 0  # TEMPORARY: debug, detections before the tray filter
  for result in results:
    for box in result.boxes:
      raw_count += 1
      x1, y1, x2, y2 = box.xyxy[0].tolist()
      x1, x2, y1, y2 = x1 + x0, x2 + x0, y1 + y0, y2 + y0  # crop -> full-frame coordinates
      cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
      inside = floor is not None and floor[cy, cx] != 0
      colour = (0, 255, 0) if inside else (0, 0, 255)  # red = rejected by tray filter
      cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), colour, 2)
      cv2.putText(frame, f"{result.names[int(box.cls[0])]} {float(box.conf[0]):.2f}",
                  (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
      if inside:
        values.append(int(result.names[int(box.cls[0])]))
  cv2.putText(frame, f"Raw detections: {raw_count}", (10, 100),
              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

  reading = tuple(sorted(values)) if len(values) == 2 else None
  recent_readings.append(reading)
  if (reading is not None and len(recent_readings) == STABLE_FRAMES
      and all(r == reading for r in recent_readings)):
    confirmed = reading

  if floor is None:
    status = f"No tray: {debug}"
  else:
    outline, _ = cv2.findContours(floor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(frame, outline, -1, (255, 200, 0), 2)
    status = f"Dice found: {len(values)} (need 2)"
    if locked_area is not None:
      status += " [tray size LOCKED, c to unlock]" if hull is not None else " [tray LOST, holding last position]"

  total_text = "Total: --" if confirmed is None else (
    f"Total: {sum(confirmed)} ({confirmed[0]} + {confirmed[1]})")
  cv2.putText(frame, total_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
  cv2.putText(frame, status, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

  if board_homography is not None:
    # Warp the live frame with the stored homography: a flat top-down board with the
    # hex lattice on top. If the lattice drifts off the tiles, the board was bumped.
    flat = warp_board(raw_frame, board_homography)
    recent_boards.append(flat)

    if auto_capture:
      # Save once the board has been still for a while AND differs from the last save.
      # Stillness compares with the board from half a second ago, not the previous frame:
      # a hand moving slowly changes little per frame but a lot over half a second.
      now = time.time()
      small = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(flat, (AUTO_SIZE, AUTO_SIZE)),
                                            cv2.COLOR_BGR2GRAY), (5, 5), 0)
      recent_small.append((now, small))
      while len(recent_small) > 1 and now - recent_small[1][0] >= AUTO_COMPARE_SECONDS:
        recent_small.popleft()  # keep only one board older than the comparison time
      old_time, old_small = recent_small[0]
      if now - old_time < AUTO_COMPARE_SECONDS * 0.8:
        still = False  # not enough history yet
      else:
        still = changed_pixels(small, old_small) <= AUTO_STILL_PIXELS
      if not still:
        still_since = None
      elif still_since is None:
        still_since = now
      if (still_since is not None and now - still_since >= AUTO_STILL_SECONDS
          and now - last_save >= AUTO_COOLDOWN_SECONDS
          and (saved_small is None or changed_pixels(small, saved_small) >= AUTO_CHANGED_PIXELS)):
        save_board_capture(recent_boards)
        saved_small, last_save = small, now

    board_view = draw_lattice(flat, board_numbers, board_warp)
    if auto_capture:
      cv2.putText(board_view, "AUTO-CAPTURE (a to stop)", (20, 40),
                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("Board (top-down)", board_view)

  cv2.imshow("iPhone Camera", frame)
  if show_mask:
    cv2.imshow(MASK_WINDOW, color_mask)

  key = cv2.waitKey(1)
  if key == ord("m"):
    show_mask = not show_mask
    if show_mask:
      open_mask_tuner()
    else:
      cv2.destroyWindow(MASK_WINDOW)
      print(f"TRAY_LOWER = {TRAY_LOWER}\nTRAY_UPPER = {TRAY_UPPER}")
  elif key == ord("c"):
    if locked_area is not None:
      locked_area, last_floor, last_center = None, None, None
      print("Tray unlocked")
    elif hull is None:
      print("No tray found, nothing to lock")
    else:
      locked_area = cv2.contourArea(hull)
      last_floor = floor.copy()
      print("Tray size locked")
  elif key == ord("b"):
    if board_homography is not None:
      board_homography = None
      recent_boards.clear()  # don't mix frames from before and after a re-lock
      auto_capture = False
      cv2.destroyWindow("Board (top-down)")
      print("Board unlocked")
    else:
      corners = find_board(raw_frame)
      if corners is None:
        print("No board found, nothing to lock")
      else:
        flat, board_homography = rectify_board(raw_frame, corners)
        # The tiles and tokens don't move during a game, so this runs once, not every frame.
        board_warp = fit_lattice(flat)
        board_numbers = read_numbers(tileNumbers, flat, DEVICE, board_warp)
        print("Board locked. Numbers by row:", [n for n, _ in board_numbers])
  elif key == ord("h"):  # TEMPORARY: training crops for the resource and number models
    if board_homography is None:
      print("Lock the board with b first")
    else:
      flat = warp_board(raw_frame, board_homography)
      stamp = int(time.time() * 1000)
      for folder, fraction in (("hexes", HEX_CROP), ("tokens", TOKEN_CROP)):
        os.makedirs(os.path.join(CAPTURE_DIR, folder), exist_ok=True)
        for i, crop_image in enumerate(crop_hexes(flat, fraction, board_warp)):
          cv2.imwrite(os.path.join(CAPTURE_DIR, folder, f"{stamp}_{i:02d}.jpg"), crop_image)
      print(f"Saved 19 hex and 19 token crops to {CAPTURE_DIR}/hexes and {CAPTURE_DIR}/tokens")
  elif key == ord("p"):  # TEMPORARY: top-down board images for the pieces model
    if board_homography is None:
      print("Lock the board with b first")
    else:
      # The clean top-down view (no lattice drawn), the same view the pieces model will run on.
      # Keep hands out of view for about half a second, or they show up as a faint smear.
      save_board_capture(recent_boards)
  elif key == ord("a"):  # TEMPORARY: auto-capture for the pieces dataset
    if board_homography is None:
      print("Lock the board with b first")
    else:
      auto_capture = not auto_capture
      recent_small.clear()
      saved_small, still_since = None, None
      print("Auto-capture on: change the board, then take your hand away" if auto_capture
            else "Auto-capture off")
  elif key in (ord("s"), ord("t")):  # TEMPORARY: capture
    image = raw_frame if key == ord("s") else crop
    if image is None:
      print("No tray found, nothing saved")
    else:
      path = os.path.join(CAPTURE_DIR, f"dice_{int(time.time() * 1000)}.jpg")
      cv2.imwrite(path, image)
      print(f"Saved {path}")
  elif key == ord("q"):
    break

camera.release()
cv2.destroyAllWindows()

