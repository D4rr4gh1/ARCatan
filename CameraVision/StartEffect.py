"""The game's opening, the "Catan sunrise": as close an imitation of the reference video's opening
as can be done with light alone (`Video by mateoandreassi [DelxpUXoULp].mp4`, 0 - 3.0 s and the
board coming up at 5.0 - 5.4 s; the video cuts to the laptop in between).

The opening (4.6 s):
1. Night (0 - 0.6 s): the board in deep blue light, a paler band curving across it.
2. First light (0.6 - 1.7 s): dark but for one pale hex at the middle of the board, with two
   thin golden grid lines crossing at its corner, and gold outlines drawn round its neighbours
   there.
3. Sunrise (1.7 - 3.0 s): a hexagonal ring of fire, red at its inner edge to purple at the rim,
   inside a thin pale blue rim. Yellow heat rises on one side and spreads round the inner edge,
   then the dark centre opens out to the rim and the fire is gone. One of the grid lines stays
   across the board throughout.
4. Day (3.0 - 4.6 s): a moment of dark, then the board fades up in daylight, warm on the hexes
   and blue on the sea frame, and settles into the normal light.

start_effect(board) starts it now. It plays like a roll effect: frame(now), done(now), skip().
"""
import math
import time
import cv2
import numpy as np
from BoardDetection import CANVAS_SIZE
from Effects import RollEffect, ease_in_out, ease_out, phase, polygon, scaled
from VideoEffects import FIRE_BANDS, VIDEO_LIGHT, colour_ramp

DURATION = 4.6  # seconds, ending with Effects.FADE_OUT into the normal light
SMALL = 4       # the night and the fire are worked out at a quarter of the size, then blurred up
NIGHT = (150, 45, 5)          # the deep blue the board is lit before the game (BGR)
NIGHT_BAND = (255, 150, 45)   # the paler band curving across it
NIGHT_EDGE = (255, 215, 150)  # the band's bright leading edge
# The grid lines are gold, with short stretches of pale blue and pink, as in the video. Each
# line runs through these colours in turn, a stretch of LINE_STRETCH pixels each.
LINE_COLOURS = [(80, 200, 255), (80, 200, 255), (255, 210, 140), (80, 200, 255), (200, 130, 255)]
LINE_STRETCH = 60
GOLD = (80, 200, 255)
# The sunrise's colours from its inner edge (0) to the board's rim (1), BGR: red, pink, purple,
# then the blue of the rim.
SUNRISE_STOPS = [(0.0, (70, 50, 235)), (0.35, (110, 60, 240)), (0.7, (230, 70, 190)),
                 (1.0, (255, 110, 120))]
SUN = (110, 235, 255)   # the yellow heat rising on one side of the ring
SUN_ANGLE = 0.0         # the side the heat rises on, in radians from the board's right
RIM = (255, 200, 130)   # the thin pale blue line round the rim during the sunrise
DAY_LAND = (170, 255, 240)  # daylight on the hexes: warm, a little green, as in the video
DAY_SEA = (255, 225, 160)   # and on the sea frame round them: pale blue

SUNRISE_LUT = colour_ramp(SUNRISE_STOPS).astype(np.float32)


def start_effect(board, now=None):
  """The game's opening on `board`, starting at `now` (by default, now). The main loop's "g"
  key and the web app's Start game step play it."""
  return StartEffect(board, time.time() if now is None else now)


class StartEffect(RollEffect):
  """The game's opening. Same use as RollEffect: frame(now), done(now), skip(). It is a roll of
  0, so it lights no hexes and needs nothing new from the main loop or the projector."""

  def __init__(self, board, start):
    super().__init__(0, board, start)
    self.style = "start"
    self.duration = DURATION
    centre = np.float32(self.centre)
    # The hex the first light falls on: the one nearest the middle of the board.
    self.first = int(np.argmin([np.linalg.norm(c - centre) for c in self.centres]))
    # The grid lines cross at its upper left corner, along two of the grid's edge directions.
    corners = self.outlines[self.first]
    self.crossing = corners[5]
    self.directions = [unit(corners[4] - corners[5]), unit(corners[0] - corners[5])]
    # Its neighbours at that corner, outlined one after the other.
    reach = 0.2 * self.hex_radius
    self.neighbours = [i for i, outline in enumerate(self.outlines) if i != self.first
                       and np.linalg.norm(outline - self.crossing, axis=1).min() < reach]

    # Per pixel at a quarter of the size: how far out from the centre towards the rim (0 at the
    # centre, 1 on the rim, hexagonal like the board), the angle round the centre, and the
    # distance from the centre of the night band's circle, off the board's lower right.
    side = CANVAS_SIZE // SMALL
    ys, xs = np.mgrid[0:side, 0:side].astype(np.float32) * SMALL + SMALL / 2
    dx, dy = xs - centre[0], ys - centre[1]
    self.reach = np.zeros((side, side), np.float32)
    outline = self.board_outline
    for a, b in zip(outline, np.roll(outline, -1, axis=0)):
      normal = unit(np.float32([b[1] - a[1], a[0] - b[0]]))
      apothem = abs(float(np.dot(a - centre, normal)))
      np.maximum(self.reach, (dx * normal[0] + dy * normal[1]) / apothem, out=self.reach)
    self.angle = np.arctan2(dy, dx)
    band_centre = centre + 1.5 * self.board_radius * np.float32([0.8, 0.6])
    self.band_distance = np.hypot(xs - band_centre[0], ys - band_centre[1]) / self.board_radius
    # Slowly drifting brightness, so the fire flickers rather than glowing evenly.
    rng = np.random.default_rng(29)
    coarse = rng.uniform(0.6, 1.0, (side // 12, side // 12)).astype(np.float32)
    self.embers = cv2.resize(coarse, (side, 2 * side), interpolation=cv2.INTER_CUBIC)

    # Daylight: warm on the hexes, blue on the sea frame round them.
    self.day = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), np.uint8)
    cv2.fillPoly(self.day, [polygon(outline)], DAY_SEA, cv2.LINE_AA)
    cv2.fillPoly(self.day, [polygon(o) for o in self.outlines], DAY_LAND, cv2.LINE_AA)

  def draw(self, canvas, t):
    self.night(canvas, t)
    self.first_light(canvas, t)
    self.sunrise(canvas, t)
    self.daylight(canvas, t)

  def night(self, canvas, t):
    """0 - 0.6 s: the board in deep blue, a paler band curving across it and drifting slowly.
    It cuts straight to dark, as the video does."""
    if t >= 0.6:
      return
    inner = 1.2 + 0.1 * t  # the band's inner edge, in board radii from its circle's centre
    across = (self.band_distance - inner) / 0.5  # 0 - 1 across the band
    band = np.clip(1 - np.abs(across - 0.5) * 2, 0, 1) ** 0.5
    edge = np.clip(1 - np.abs(self.band_distance - inner) / 0.025, 0, 1)
    small = np.float32(NIGHT) + band[..., None] * (np.float32(NIGHT_BAND) - NIGHT)
    small = np.maximum(small, edge[..., None] * np.float32(NIGHT_EDGE))
    small *= ease_out(phase(t, 0, 0.12))  # a quick fade from the normal light, not a flash
    self.blit(canvas, small, blur=1)

  def first_light(self, canvas, t):
    """0.6 - 1.7 s: one pale hex with two golden grid lines crossing at its corner, and gold
    outlines drawn round its neighbours there from 1.1 s. The line along the hex's edge
    stays through the sunrise, fading with it."""
    if not 0.6 <= t < 3.0:
      return
    if t < 1.7:
      cv2.fillPoly(canvas, [polygon(self.outlines[self.first])], VIDEO_LIGHT, cv2.LINE_AA)
      grow = ease_out(phase(t, 0.6, 0.8)) * 2 * self.board_radius
      for direction in self.directions:
        grid_line(canvas, self.crossing, direction, grow, 1.0)
      for n, i in enumerate(self.neighbours):
        traced = ease_in_out(phase(t, 1.1 + 0.2 * n, 1.35 + 0.2 * n))
        if traced > 0:
          outline = self.outlines[i]
          start = int(np.argmin(np.linalg.norm(outline - self.crossing, axis=1)))
          points = np.roll(outline, -start, axis=0)  # drawn from the crossing round
          cv2.polylines(canvas, [polygon(part_of(np.vstack([points, points[:1]]), traced))],
                        False, GOLD, 3, cv2.LINE_AA)
    else:
      strength = 0.6 * (1 - phase(t, 2.8, 3.0))
      grid_line(canvas, self.crossing, self.directions[0], 2 * self.board_radius, strength)

  def sunrise(self, canvas, t):
    """1.7 - 3.0 s: a hexagonal ring of fire round a dark centre. Yellow heat rises on one side
    from 2.0 s and spreads round the inner edge by 2.7 s; from 2.75 s the dark centre opens to
    the rim and the fire goes."""
    if not 1.7 <= t < 3.0:
      return
    hole = 0.45 + 0.03 * math.sin(t * 7) + 0.52 * ease_in_out(phase(t, 2.75, 3.0))
    ring = (self.reach - hole) / (1 - hole)  # 0 at the inner edge, 1 at the rim
    inside = (ring >= 0) & (self.reach <= 1)
    steps = np.clip(np.floor(ring * FIRE_BANDS) / (FIRE_BANDS - 1), 0, 1)  # stepped bands
    small = SUNRISE_LUT[np.uint8(steps * 255)]
    # The heat: brightest at the inner edge on the sun's side, spreading round as it rises.
    spread = math.pi * 0.85 * ease_in_out(phase(t, 2.0, 2.7))
    if spread > 0:
      away = np.abs((self.angle - SUN_ANGLE + math.pi) % (2 * math.pi) - math.pi)
      heat = np.clip(1 - away / spread, 0, 1) * np.clip(1 - ring * 1.4, 0, 1)
      heat *= 0.4 + 0.6 * phase(t, 2.0, 2.4)
      small += heat[..., None] * (np.float32(SUN) - small)
    rise = int(t * 100) % self.reach.shape[0]  # the embers drift up the board
    small *= (self.embers[rise:rise + self.reach.shape[0]] * inside)[..., None]
    small *= phase(t, 1.7, 1.8) * (1 - phase(t, 2.9, 3.0))
    self.blit(canvas, small, blur=1.5)
    rim = self.centre + 0.985 * (self.board_outline - self.centre)  # just inside the light's edge
    cv2.polylines(canvas, [polygon(rim)], True, scaled(RIM, 1 - phase(t, 2.85, 3.0)), 3, cv2.LINE_AA)

  def daylight(self, canvas, t):
    """3.2 - 3.6 s: the board fades up from dark in daylight, which holds until the normal light
    takes over (RollEffect.frame, over the last FADE_OUT seconds)."""
    up = ease_in_out(phase(t, 3.2, 3.6))
    if up > 0:
      cv2.max(canvas, cv2.convertScaleAbs(self.day, alpha=up), dst=canvas)

  def blit(self, canvas, small, blur):
    """Lights a quarter-size float image onto the canvas, blurred up to full size."""
    small = cv2.GaussianBlur(np.uint8(np.clip(small, 0, 255)), (0, 0), blur)
    cv2.max(canvas, cv2.resize(small, canvas.shape[1::-1]), dst=canvas)


def unit(vector):
  return np.float32(vector) / max(float(np.linalg.norm(vector)), 1e-6)


def part_of(points, fraction):
  """The first `fraction` of a path by length, as if being drawn."""
  lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
  left = fraction * lengths.sum()
  for k, length in enumerate(lengths):
    if left <= length:
      return np.vstack([points[:k + 1], points[k] + (points[k + 1] - points[k]) * left / length])
    left -= length
  return points


def grid_line(canvas, crossing, direction, length, strength):
  """A thin grid line through `crossing` both ways along `direction`, `length` pixels each
  way, in LINE_COLOURS stretches."""
  if strength <= 0:
    return
  for way in (1, -1):
    for k in range(int(length // LINE_STRETCH) + 1):
      a = crossing + way * direction * k * LINE_STRETCH
      b = crossing + way * direction * min((k + 1) * LINE_STRETCH, length)
      colour = scaled(LINE_COLOURS[k % len(LINE_COLOURS)], strength)
      cv2.line(canvas, tuple(polygon(a)), tuple(polygon(b)), colour, 3, cv2.LINE_AA)
