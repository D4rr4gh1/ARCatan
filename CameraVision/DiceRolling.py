from collections import deque
import cv2
import numpy as np

# Tray floor colour range in OpenCV HSV (H: 0-179, S and V: 0-255). Tune with the "m" sliders.
TRAY_LOWER = [86, 100, 15]
TRAY_UPPER = [106, 255, 185]
MIN_TRAY_AREA = 0.002  # smallest accepted floor, as a fraction of the frame
EDGE_MARGIN = 5     # pixels trimmed from the floor edge to exclude walls and rim
CROP_PADDING = 30     # extra pixels around the floor when cropping for the model
STABLE_FRAMES = 10    # consecutive identical two-dice readings needed to confirm a roll
REARM_FRAMES = 5      # consecutive frames without the confirmed roll before the next roll can be
                      # confirmed, so the same roll twice counts twice but a flicker doesn't
HEX_MIN_SIDES = 5     # accepted corner count of the simplified outline; the floor is
HEX_MAX_SIDES = 7     # a hexagon, but perspective and noise can add or merge corners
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


def close_mask_tuner():
  """Closes the sliders and prints the tuned range, to paste into the constants above."""
  cv2.destroyWindow(MASK_WINDOW)
  print(f"TRAY_LOWER = {TRAY_LOWER}\nTRAY_UPPER = {TRAY_UPPER}")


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
  # (for tuning).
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


class DiceTracker:
  """Tracks the dice tray and reads the dice in it, one camera frame at a time.

  Call update() with every frame. A roll is confirmed once the same two dice have been
  read for STABLE_FRAMES frames in a row. Then the tracker waits until that roll has been
  gone (dice picked up or moving) for REARM_FRAMES frames before it confirms another, so a
  roll is reported once. draw() shows what the last update saw."""

  def __init__(self, model, device):
    self.model, self.device = model, device
    self.locked_area = None   # tray size locked with toggle_lock(); the tray is then tracked by size
    self.last_floor = None    # last floor the tracker found, held while the tray is lost
    self.last_center = None
    self.recent_readings = deque(maxlen=STABLE_FRAMES)
    self.confirmed = None     # last roll that stayed identical for STABLE_FRAMES frames
    self.armed = True         # whether a new roll can be confirmed
    self.gone_frames = 0      # consecutive frames without the confirmed roll, while not armed
    # What the last update saw, for draw().
    self.floor = self.hull = self.color_mask = self.crop_box = None
    self.debug = ""
    self.detections = []      # (x1, y1, x2, y2), value, confidence, inside the tray

  def update(self, frame):
    """Finds the tray and reads the dice. Returns the roll (two sorted values) on the frame
    it is confirmed, else None."""
    floor, self.color_mask, self.debug, self.hull = find_tray_floor(
      frame, self.locked_area, self.last_center)
    if self.locked_area is not None:
      if floor is not None:
        self.last_floor = floor
        moments = cv2.moments(self.hull)
        self.last_center = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
      else:
        floor = self.last_floor  # tray lost (hand, glare): hold its last position
    self.floor = floor

    # Run the model on the tray region only, so the dice fill more of its input.
    self.crop_box, self.detections = None, []
    if floor is not None and floor.any():
      x, y, w, h = cv2.boundingRect(floor)
      x0, y0 = max(x - CROP_PADDING, 0), max(y - CROP_PADDING, 0)
      x1c = min(x + w + CROP_PADDING, frame.shape[1])
      y1c = min(y + h + CROP_PADDING, frame.shape[0])
      self.crop_box = (x0, y0, x1c, y1c)
      for result in self.model(frame[y0:y1c, x0:x1c], verbose=False, device=self.device):
        # The boxes are brought off the GPU together, as reading each value from it separately
        # costs about 0.7 ms a frame.
        for box in result.boxes.cpu():
          x1, y1, x2, y2 = box.xyxy[0].tolist()
          x1, x2, y1, y2 = x1 + x0, x2 + x0, y1 + y0, y2 + y0  # crop -> full-frame coordinates
          inside = floor[int((y1 + y2) / 2), int((x1 + x2) / 2)] != 0
          self.detections.append(((x1, y1, x2, y2), int(result.names[int(box.cls[0])]),
                                  float(box.conf[0]), inside))

    values = [value for _, value, _, inside in self.detections if inside]
    return self.add_reading(tuple(sorted(values)) if len(values) == 2 else None)

  def add_reading(self, reading):
    """Adds one frame's reading (two sorted values, or None). Returns the roll if this frame
    confirmed a new one, else None."""
    self.recent_readings.append(reading)
    if not self.armed:
      self.gone_frames = self.gone_frames + 1 if reading != self.confirmed else 0
      self.armed = self.gone_frames >= REARM_FRAMES
      return None
    if (reading is not None and len(self.recent_readings) == STABLE_FRAMES
        and all(r == reading for r in self.recent_readings)):
      self.confirmed, self.armed, self.gone_frames = reading, False, 0
      return reading
    return None

  def locked_hull(self):
    """The tray's outline, but only while its size is locked: before that the tracker can take
    the board for the tray, as both are blue hexagons."""
    return self.hull if self.locked_area is not None else None

  def toggle_lock(self):
    """Locks the tray's current size, so it is tracked by size as it moves, or unlocks it.
    Returns a message saying what happened."""
    if self.locked_area is not None:
      self.locked_area, self.last_floor, self.last_center = None, None, None
      return "Tray unlocked"
    if self.hull is None:
      return "No tray found, nothing to lock"
    self.locked_area = cv2.contourArea(self.hull)
    self.last_floor = self.floor.copy()
    return "Tray size locked"

  def draw(self, frame):
    """Draws the tray, the dice boxes and the roll onto frame."""
    if self.crop_box is not None:
      x0, y0, x1, y1 = self.crop_box
      cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 255), 1)
    for (x1, y1, x2, y2), value, confidence, inside in self.detections:
      colour = (0, 255, 0) if inside else (0, 0, 255)  # red = rejected by tray filter
      cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), colour, 2)
      cv2.putText(frame, f"{value} {confidence:.2f}", (int(x1), int(y1) - 5),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
    # Detections before the tray filter, for tuning.
    cv2.putText(frame, f"Raw detections: {len(self.detections)}", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    if self.floor is None:
      status = f"No tray: {self.debug}"
    else:
      outline, _ = cv2.findContours(self.floor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
      cv2.drawContours(frame, outline, -1, (255, 200, 0), 2)
      found = sum(inside for _, _, _, inside in self.detections)
      status = f"Dice found: {found} (need 2)"
      if self.locked_area is not None:
        status += (" [tray size LOCKED, c to unlock]" if self.hull is not None
                   else " [tray LOST, holding last position]")

    total_text = "Total: --" if self.confirmed is None else (
      f"Total: {sum(self.confirmed)} ({self.confirmed[0]} + {self.confirmed[1]})")
    cv2.putText(frame, total_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, status, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
