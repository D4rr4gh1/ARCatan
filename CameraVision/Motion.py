"""Cheap change checks on small grey copies of part of the camera frame, so the models only run
when there is something new to read: the pieces once hands are off the board (BoardWatch), the
dice once something in the tray has moved (DiceRolling.DiceTracker).
"""
import cv2
import numpy as np

THUMB_WIDTH = 160   # pixels across the small copy that changes are measured on
CHANGE_LEVEL = 25   # grey levels a pixel must change by to count as changed
# The board, between two frames, counts as moving (a hand passing over it) when this fraction of
# it changes. Placing a piece changes far less, and only while the hand is there.
BOARD_MOTION = 0.005
STILL_SECONDS = 0.6  # the board must be still this long before its pieces are read
# A still board this different from the last reading is covered, by a hand resting on it, not
# changed by play: a turn's pieces change about 1% of it.
BOARD_COVERED = 0.03
# A board that stays still but covered this long is read anyway, so a nudged camera or a change
# in the room's light can't stop the readings for good.
TRUST_SECONDS = 5.0


def thumbnail(frame, box, mask=None):
  """A small, blurred grey copy of `box` (x0, y0, x1, y1) of the frame, with what is outside
  `mask` (the same size as the thumbnail) blacked out."""
  x0, y0, x1, y1 = box
  crop = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
  height = max(int(THUMB_WIDTH * (y1 - y0) / max(x1 - x0, 1)), 1)
  small = cv2.GaussianBlur(cv2.resize(crop, (THUMB_WIDTH, height), interpolation=cv2.INTER_AREA),
                           (5, 5), 0)
  return small if mask is None else cv2.bitwise_and(small, small, mask=mask)


def changed(a, b, mask=None):
  """The fraction of pixels (inside `mask`) that differ by more than CHANGE_LEVEL between two
  thumbnails, or 1 if they can't be compared."""
  if a is None or b is None or a.shape != b.shape:
    return 1.0
  moved = cv2.absdiff(a, b) > CHANGE_LEVEL
  if mask is None:
    return float(moved.mean())
  inside = mask > 0
  return float(moved[inside].mean()) if inside.any() else 0.0


class BoardWatch:
  """Watches the board for hands, so its pieces are only read while nothing is over it: once it
  has been still for STILL_SECONDS and looks like it did at the last reading (not covered).

  Call update() with every frame, ready() before a reading and read() after one."""

  def __init__(self, board, frame_shape):
    corners = cv2.perspectiveTransform(np.float32(board.layout.outline)[None],
                                       np.linalg.inv(board.homography))[0]
    height, width = frame_shape[:2]
    x0, y0 = np.maximum(np.floor(corners.min(axis=0)), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(corners.max(axis=0)), [width, height]).astype(int)
    self.box = (x0, y0, x1, y1)
    scale = THUMB_WIDTH / max(x1 - x0, 1)
    self.mask = np.zeros((max(int(THUMB_WIDTH * (y1 - y0) / max(x1 - x0, 1)), 1), THUMB_WIDTH),
                         np.uint8)
    # Only the board itself: the dice tray or a hand beside it isn't a hand over it.
    cv2.fillPoly(self.mask, [np.int32((corners - [x0, y0]) * scale)], 255)
    self.previous = self.reference = self.current = None
    self.moved_at = 0.0
    self.status = "still"

  def update(self, frame, now):
    self.current = thumbnail(frame, self.box, self.mask)
    if changed(self.current, self.previous, self.mask) > BOARD_MOTION:
      self.moved_at = now
    self.previous = self.current

  def ready(self, now):
    """Whether the pieces can be read now."""
    still = now - self.moved_at
    if still < STILL_SECONDS:
      self.status = "moving"
      return False
    if (self.reference is not None and still < TRUST_SECONDS
        and changed(self.current, self.reference, self.mask) > BOARD_COVERED):
      self.status = "covered"
      return False
    self.status = "still"
    return True

  def read(self):
    """Takes the board as it is now as the last reading's."""
    self.reference = self.current
