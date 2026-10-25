"""What the projector shows on the board: its normal light, and the effect played for each roll.

Everything here is drawn on the top-down board (a CANVAS_SIZE square, in board pixels), and
Projection.render warps it onto the projector. Drawn there, shapes and text lie flat on the
board however the projector is angled.

A roll plays in one of two styles (STYLES, switched with "e" in the main loop):
- subtle: the number fades in, then the hexes that produce fade up in their resource's tint and
  a dot of light runs from each to the settlements and cities on its corners.
- flashy: the number swirls in, splits and flies to its hexes, which fill with light from the
  token outward; streams of light then run to the pieces, which flash as they are hit.
A 7 lights no hexes. Flashy: the board flares red, a red 7 slams down and beats like a heart
while the board smoulders, then the robber, a little masked ninja, appears on its hex in a puff
of smoke, looks about and runs across the board and off it, headband tails streaming and dust
kicking up, leaving its hex pulsing red.
Subtle: a red 7, then the robber's hex pulses.
VideoEffects.py holds a second set, imitating the reference video, built on RollEffect.
Every effect ends by fading back to the normal light, and RollEffect.skip() cuts it short.
"""
import math
import cv2
import numpy as np
from BoardDetection import CANVAS_SIZE, DRAW_COLOURS

NORMAL_LIGHT = (255, 255, 255)  # the board's normal look: even white light
ROBBER_LIGHT = (0, 0, 255)      # a numbered hex the robber is on is lit red instead
# The red covers this much of the hex, about its centre, so it stops short of the corners and
# edges: red light on a settlement, city or road there would throw its colour reading.
ROBBER_LIGHT_SIZE = 0.8
# The lit area is the board frame grown by this much. No margin: with the light aligned (`a`)
# it lands within a few pixels of the frame, and any margin is light spilling onto the table.
BOARD_MARGIN = 1.0

# Player labels ("Gabete / 2 VP", as in the video) are lit on the table just off the board, in
# front of each player's side of the frame and facing them: on the board's sea they would cover
# the ports. They are drawn on a table canvas reaching TABLE_MARGIN past the board canvas.
TABLE_MARGIN = 220   # board pixels of table round the board canvas, for the labels
LABEL_HEIGHT = 80    # board pixels; the board's frame is about 950 across
LABEL_GAP = 18       # board pixels between the frame's edge and a label
LABEL_WIDTH = 0.85   # widest a label may be, as a fraction of its side of the frame
LABEL_FONT = cv2.FONT_HERSHEY_DUPLEX

STYLES = ("flashy", "subtle")
DURATIONS = {"subtle": 2.8, "flashy": 4.0}        # seconds, for a roll that lights hexes
SEVEN_DURATIONS = {"subtle": 2.8, "flashy": 5.6}  # seconds, for a 7
FADE_OUT = 0.4  # the last seconds of every effect, fading back to the normal light
# Light tints (BGR) for the hexes that produce, by resource. Pale, because the light is coloured
# again by the tile it lands on, and a deep tint on a deep-coloured tile comes out nearly black.
RESOURCE_TINTS = {"brick": (90, 140, 255), "forest": (120, 255, 140), "ore": (255, 205, 170),
                  "sheep": (170, 255, 210), "wheat": (100, 220, 255)}
GLOW = (80, 200, 255)  # the golden glow round the flashy number
RED = (0, 0, 255)
FONT = cv2.FONT_HERSHEY_DUPLEX
ROBBER_SIZE = 2.0  # height of the running robber, in hex radii
# The robber is a ninja drawn as an outlined cartoon: white light, with its outlines left dark,
# so its overlapping limbs stay apart.
ROBBER_BODY = (225, 225, 225)
ROBBER_SMOKE = (200, 200, 210)  # the puff it appears in
NUMBER_HEIGHT = 1 / 3  # height of the rolled number, as a fraction of the board's height
TOKEN_HEIGHT = 0.45    # height of a number as it lands on its token, in hex radii
PIECE_REACH = 0.35     # a piece within this many hex radii of a hex's corner is on that hex


def phase(t, start, end):
  """How far t is through [start, end], from 0 to 1."""
  return min(max((t - start) / (end - start), 0.0), 1.0)


def ease_out(x):
  return 1 - (1 - x) ** 3


def ease_in_out(x):
  return 3 * x ** 2 - 2 * x ** 3


def ease_out_back(x):
  """Overshoots 1 a little before settling, like something landing with a bounce."""
  return 1 + 2.7 * (x - 1) ** 3 + 1.7 * (x - 1) ** 2


def scaled(colour, strength):
  return tuple(int(c * min(max(strength, 0.0), 1.0)) for c in colour)


def polygon(points):
  return np.int32(np.round(points))


def text_mask(text, centre, height, angle=0.0):
  """A canvas-sized mask of the text, `height` pixels tall, centred on `centre` and turned
  `angle` degrees anticlockwise."""
  mask = np.zeros((CANVAS_SIZE, CANVAS_SIZE), np.uint8)
  if height < 4:
    return mask
  scale = height / 22  # Hershey glyphs are about 22 px tall at scale 1
  thickness = max(2, int(scale * 2))
  (width, text_height), _ = cv2.getTextSize(text, FONT, scale, thickness)
  side = int(max(width, text_height) * 1.6) + 2 * thickness  # room to turn it in
  patch = np.zeros((side, side), np.uint8)
  cv2.putText(patch, text, ((side - width) // 2, (side + text_height) // 2), FONT, scale, 255,
              thickness, cv2.LINE_AA)
  turn = cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1.0)
  turn[:, 2] += np.float32(centre) - side / 2
  return cv2.warpAffine(patch, turn, (CANVAS_SIZE, CANVAS_SIZE), dst=mask)


def paint(canvas, mask, colour, strength=1.0):
  """Lights the mask (0-255) on the canvas in `colour`, keeping whatever is brighter, as light
  adds up rather than covering what's under it."""
  layer = cv2.merge([cv2.convertScaleAbs(mask, alpha=c / 255 * strength) for c in colour])
  cv2.max(canvas, layer, dst=canvas)


def glow(canvas, mask, colour, strength, spread):
  """Paints a soft halo round the mask, `spread` pixels wide."""
  small = cv2.resize(mask, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
  # Blurred in floating point: OpenCV's blur of 8-bit images is slow for wide halos (up to
  # 70 ms a frame for the slammed 7), and this is over 10 times faster for the same halo.
  halo = cv2.resize(cv2.GaussianBlur(np.float32(small), (0, 0), max(spread / 4, 1)), mask.shape[::-1])
  paint(canvas, halo, colour, strength * 2)


def normal_canvas(board):
  """The board's normal look: white light on the board, and red on a numbered hex the robber
  is on."""
  canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), np.uint8)
  centre = board.layout.outline.mean(axis=0)
  cv2.fillPoly(canvas, [polygon(centre + BOARD_MARGIN * (board.layout.outline - centre))],
               NORMAL_LIGHT, cv2.LINE_AA)
  robber = board.robber_hex()
  if robber is not None and board.numbers[robber][0] is not None:  # not on the desert
    hex_centre = np.float32(board.centres[robber])
    cv2.fillPoly(canvas, [polygon(hex_centre + ROBBER_LIGHT_SIZE * (board.outlines[robber] - hex_centre))],
                 ROBBER_LIGHT, cv2.LINE_AA)
  return canvas


def table_to_board():
  """Maps table canvas pixels to board canvas pixels."""
  return np.float64([[1, 0, -TABLE_MARGIN], [0, 1, -TABLE_MARGIN], [0, 0, 1]])


def seat_sides(board):
  """Each seat's side of the frame: (middle of its outer edge, outward normal, length). Seat k
  is the side from frame corner k to corner k + 1."""
  outline = np.float32(board.layout.outline)
  centre = outline.mean(axis=0)
  sides = []
  for k in range(6):
    a, b = outline[k], outline[(k + 1) % 6]
    along = (b - a) / np.linalg.norm(b - a)
    normal = np.float32([along[1], -along[0]])
    if np.dot((a + b) / 2 - centre, normal) < 0:
      normal = -normal
    sides.append(((a + b) / 2, normal, float(np.linalg.norm(b - a))))
  return sides


def label_patch(name, points, colour, height, max_width):
  """A label drawn flat: the name over its points, with a bar of the player's colour down the
  left, lit on black."""
  name_scale = height * 0.44 / 22   # Hershey glyphs are about 22 px tall at scale 1
  points_scale = height * 0.3 / 22
  thickness = max(1, int(height / 22))
  text = f"{points} VP"
  name_width = cv2.getTextSize(name, LABEL_FONT, name_scale, thickness)[0][0]
  if name_width > max_width - height * 0.5:  # a long name is shrunk to fit
    name_scale *= (max_width - height * 0.5) / name_width
    name_width = cv2.getTextSize(name, LABEL_FONT, name_scale, thickness)[0][0]
  points_width = cv2.getTextSize(text, LABEL_FONT, points_scale, thickness)[0][0]
  width = int(height * 0.5 + max(name_width, points_width))
  patch = np.zeros((int(height), width, 3), np.uint8)
  cv2.rectangle(patch, (0, 0), (int(height * 0.12), int(height)), DRAW_COLOURS.get(colour, NORMAL_LIGHT), -1)
  left = int(height * 0.3)
  cv2.putText(patch, name, (left, int(height * 0.52)), LABEL_FONT, name_scale, NORMAL_LIGHT,
              thickness, cv2.LINE_AA)
  cv2.putText(patch, text, (left, int(height * 0.88)), LABEL_FONT, points_scale, NORMAL_LIGHT,
              thickness, cv2.LINE_AA)
  return patch


def label_canvas(board, labels):
  """The players' labels, each (name, colour, points, seat) as from Game.labels(), on the table
  canvas: just off the frame in front of each seat, readable from it (the text runs along the
  side with its top towards the board). Players sharing a seat are spread along it."""
  size = CANVAS_SIZE + 2 * TABLE_MARGIN
  canvas = np.zeros((size, size, 3), np.uint8)
  sides = seat_sides(board)
  by_seat = {}
  for label in labels:
    by_seat.setdefault(label[3] % 6, []).append(label)
  for seat, group in by_seat.items():
    middle, normal, length = sides[seat]
    along = np.float32([normal[1], -normal[0]])  # the reader's right, looking in from the seat
    for n, (name, colour, points, _) in enumerate(group):
      patch = label_patch(name, points, colour, LABEL_HEIGHT, LABEL_WIDTH * length / len(group))
      spot = (middle + normal * (LABEL_GAP + LABEL_HEIGHT / 2) + TABLE_MARGIN
              + along * length * ((n + 0.5) / len(group) - 0.5))
      h, w = patch.shape[:2]
      # Patch x runs along the side, patch y outwards, so its top faces the board.
      place = np.float32([[along[0], normal[0], 0], [along[1], normal[1], 0]])
      place[:, 2] = spot - place[:, :2] @ np.float32([w / 2, h / 2])
      cv2.max(canvas, cv2.warpAffine(patch, place, (size, size)), dst=canvas)
  return canvas


def resource_flows(board, hexes):
  """Where resources go from each hex: (hex, piece position, 1 for a settlement or 2 for a city)
  for every settlement and city on the hex's corners, from the latest pieces reading."""
  flows = []
  for i in hexes:
    centre, corners = np.float32(board.centres[i]), np.float32(board.outlines[i])
    reach = PIECE_REACH * np.linalg.norm(corners[0] - centre)
    for kind, _, slot, *_ in board.pieces:
      if kind in ("settlement", "city") and slot is not None:
        position = np.float32(board.vertices[slot])
        if np.linalg.norm(corners - position, axis=1).min() < reach:
          flows.append((i, position, 2 if kind == "city" else 1))
  return flows


class RollEffect:
  """One roll as the projector shows it. frame(now) draws it at a moment in time."""

  def __init__(self, total, board, start, style=STYLES[0]):
    self.total, self.start, self.style = total, start, style
    self.producing, self.blocked = board.rolled_hexes(total)
    self.duration = (SEVEN_DURATIONS if total == 7 else DURATIONS)[style]
    outline = board.layout.outline
    self.centre = outline.mean(axis=0)
    self.board_outline = np.float32(outline)
    self.number_height = NUMBER_HEIGHT * np.ptp(outline[:, 1])
    self.board_radius = np.linalg.norm(outline - self.centre, axis=1).max()
    self.board_mask = np.zeros((CANVAS_SIZE, CANVAS_SIZE), np.uint8)
    cv2.fillPoly(self.board_mask, [polygon(outline)], 255)
    self.normal = normal_canvas(board)  # what it fades back to
    self.centres = [np.float32(c) for c in board.centres]
    self.outlines = [np.float32(o) for o in board.outlines]
    self.hex_radius = float(np.linalg.norm(self.outlines[0][0] - self.centres[0]))
    # Each hex that matches the roll at full strength: producing ones in their resource's tint,
    # blocked ones red.
    self.lit = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), np.uint8)
    for i in self.producing:
      cv2.fillPoly(self.lit, [polygon(self.outlines[i])],
                   RESOURCE_TINTS.get(board.resources[i][0], NORMAL_LIGHT), cv2.LINE_AA)
    for i in self.blocked:
      cv2.fillPoly(self.lit, [polygon(self.outlines[i])], RED, cv2.LINE_AA)
    self.tints = {i: RESOURCE_TINTS.get(board.resources[i][0], NORMAL_LIGHT) for i in self.producing}
    self.flows = resource_flows(board, self.producing)
    robber = board.robber_hex()
    self.robber = robber
    self.robber_point = self.centres[robber] if robber is not None else np.float32(self.centre)
    self.flicker = np.random.default_rng(total).uniform(0, 2 * math.pi, (len(self.centres), 2))
    self.skipped = False

  def skip(self):
    self.skipped = True

  def done(self, now):
    return self.skipped or now - self.start >= self.duration

  def frame(self, now):
    """The effect at time `now`, on the top-down board."""
    t = now - self.start
    canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), np.uint8)
    self.draw(canvas, t)
    back = phase(t, self.duration - FADE_OUT, self.duration)
    if back > 0:
      canvas = cv2.addWeighted(canvas, 1 - back, self.normal, back, 0)
    return cv2.bitwise_and(canvas, canvas, mask=self.board_mask)  # no light off the board

  def draw(self, canvas, t):
    """Draws the effect `t` seconds in onto the dark canvas."""
    if self.total == 7:
      (self.flashy_seven if self.style == "flashy" else self.subtle_seven)(canvas, t)
    else:
      (self.flashy_roll if self.style == "flashy" else self.subtle_roll)(canvas, t)

  # --- Drawing pieces shared by the effects ---

  def number(self, canvas, centre, height, strength, colour=NORMAL_LIGHT, angle=0.0, halo=None):
    mask = text_mask(str(self.total), centre, height, angle)
    if halo is not None:
      glow(canvas, mask, halo, strength, height * 0.25)
    paint(canvas, mask, colour, strength)

  def lit_hexes(self, canvas, strength, mask=None):
    layer = cv2.convertScaleAbs(self.lit, alpha=min(max(strength, 0.0), 1.0))
    if mask is not None:
      layer = cv2.bitwise_and(layer, layer, mask=mask)
    cv2.max(canvas, layer, dst=canvas)

  def ring(self, canvas, centre, radius, colour, strength, thickness):
    if radius > 0 and strength > 0:
      cv2.circle(canvas, tuple(np.int32(centre)), int(radius), scaled(colour, strength),
                 max(int(thickness), 1), cv2.LINE_AA)

  def streams(self, canvas, t, start, travel, per_piece, spread, size):
    """Light running from each producing hex to its pieces: `per_piece` dots per resource
    (a city takes two), launched over `spread` seconds from `start`, each taking `travel`
    seconds. A piece flashes as each dot reaches it."""
    for n, (i, target, count) in enumerate(self.flows):
      source, tint = self.centres[i], self.tints[i]
      route = target - source
      side = np.float32([-route[1], route[0]]) * (0.25 if n % 2 else -0.25)  # curve the path
      dots = per_piece * count
      for k in range(dots):
        launch = start + spread * k / max(dots - 1, 1)
        p = phase(t, launch, launch + travel)
        if 0 < p < 1:
          q = ease_in_out(p)
          point = source + route * q + side * 4 * q * (1 - q)
          cv2.circle(canvas, tuple(np.int32(point)), int(size), tint, -1, cv2.LINE_AA)
          cv2.circle(canvas, tuple(np.int32(point)), max(int(size / 2), 1), NORMAL_LIGHT, -1, cv2.LINE_AA)
        hit = t - (launch + travel)
        if 0 <= hit < 0.3:
          self.ring(canvas, target, self.hex_radius * (0.15 + 0.35 * hit / 0.3), tint,
                    1 - hit / 0.3, size / 2)

  # --- A roll that lights hexes ---

  def subtle_roll(self, canvas, t):
    # The number fades in and grows slightly, holds, then gives way to the hexes.
    shown = ease_out(phase(t, 0, 0.4)) * (1 - phase(t, 0.7, 1.0))
    if shown > 0:
      self.number(canvas, self.centre, self.number_height * (0.85 + 0.15 * ease_out(phase(t, 0, 0.4))),
                  shown)
    hexes = ease_in_out(phase(t, 0.7, 1.1))
    if hexes > 0:
      self.lit_hexes(canvas, hexes * (0.92 + 0.08 * math.cos(2 * math.pi * 1.2 * (t - 1.1))))
    self.streams(canvas, t, 1.1, 0.7, 1, 0.2, self.hex_radius * 0.07)

  def flashy_roll(self, canvas, t):
    targets = self.producing + self.blocked
    # 0 - 0.8 s: the number swirls in, overshooting its size, then pulses while it holds.
    if t < 1.2:
      grow = ease_out_back(phase(t, 0, 0.8))
      pulse = 1 + 0.05 * math.sin(2 * math.pi * 2.5 * max(t - 0.8, 0))
      self.number(canvas, self.centre, self.number_height * grow * pulse, min(1, t / 0.3),
                  angle=-540 * (1 - ease_out(phase(t, 0, 0.8))), halo=GLOW)
      if self.total in (2, 12):  # rare rolls get a burst of rings
        for k in range(3):
          p = phase(t, 0.6 + 0.12 * k, 1.2 + 0.12 * k)
          self.ring(canvas, self.centre, self.board_radius * ease_out(p), GLOW, 1 - p, 8)
    # 1.2 - 1.7 s: it splits and flies to each matching hex, shrinking to token size, while a
    # shockwave runs out across the board.
    fly = phase(t, 1.2, 1.7)
    if 0 < fly < 1:
      q = ease_in_out(fly)
      height = self.number_height * (1 - q) + TOKEN_HEIGHT * self.hex_radius * q
      for i in targets:
        self.number(canvas, self.centre + (self.centres[i] - self.centre) * q, height, 1, halo=GLOW)
      self.ring(canvas, self.centre, self.board_radius * ease_out(fly), GLOW, 1 - fly, 10)
    # 1.7 - 2.1 s: each hex fills with light from its token outward, flashing white as it lands.
    fill = ease_out(phase(t, 1.7, 2.1))
    if fill > 0:
      grown = np.zeros((CANVAS_SIZE, CANVAS_SIZE), np.uint8)
      for i in targets:
        cv2.circle(grown, tuple(np.int32(self.centres[i])), int(1.1 * self.hex_radius * fill), 255, -1)
      pulse = 0.85 + 0.15 * math.cos(2 * math.pi * 1.5 * max(t - 2.1, 0))
      self.lit_hexes(canvas, pulse, grown)
      for i in self.blocked:  # once filled, the robber's hex blinks red twice, then stays dim
        if t > 2.1:
          blink = 0.5 + 0.5 * abs(math.cos(math.pi * phase(t, 2.1, 2.9) * 2))
          cv2.fillPoly(canvas, [polygon(self.outlines[i])], scaled(RED, blink), cv2.LINE_AA)
      flash = 1 - phase(t, 1.9, 2.4)
      if flash > 0:
        white = np.zeros((CANVAS_SIZE, CANVAS_SIZE), np.uint8)
        for i in self.producing:
          cv2.fillPoly(white, [polygon(self.outlines[i])], 255)
        paint(canvas, cv2.bitwise_and(white, grown), NORMAL_LIGHT, flash)
    # 2.2 - 3.4 s: streams of light run to the pieces on the lit hexes.
    self.streams(canvas, t, 2.2, 0.5, 5, 0.7, self.hex_radius * 0.06)

  # --- A 7 ---

  def subtle_seven(self, canvas, t):
    shown = ease_out(phase(t, 0, 0.4)) * (1 - phase(t, 1.0, 1.4))
    if shown > 0:
      self.number(canvas, self.centre, self.number_height, shown, RED)
    if self.robber is not None:
      pulse = phase(t, 1.2, 1.5) * (0.6 + 0.4 * math.cos(2 * math.pi * 1.5 * max(t - 1.5, 0)))
      cv2.fillPoly(canvas, [polygon(self.outlines[self.robber])], scaled(RED, pulse), cv2.LINE_AA)

  def flashy_seven(self, canvas, t):
    # 0 - 0.35 s: the whole board flares red.
    flare = 1 - ease_out(phase(t, 0, 0.35))
    if flare > 0:
      paint(canvas, self.board_mask, RED, flare)
    # 0.6 - 3.0 s: the board smoulders, each hex flickering dark red, dying down as the robber
    # runs.
    smoulder = phase(t, 0.6, 1.0) * (1 - phase(t, 2.6, 3.2))
    if smoulder > 0:
      for i, outline in enumerate(self.outlines):
        a, b = self.flicker[i]
        flicker = 0.18 + 0.12 * math.sin(7 * t + a) + 0.06 * math.sin(17 * t + b)
        cv2.fillPoly(canvas, [polygon(outline)], scaled(RED, smoulder * flicker), cv2.LINE_AA)
    # 2.6 s on: the robber's hex glows red, brighter and pulsing once the robber has gone.
    if self.robber is not None and t > 2.6:
      gone = phase(t, 4.2, 4.5)
      pulse = phase(t, 2.6, 2.9) * (0.4 + gone * (0.25 + 0.35 * math.cos(2 * math.pi * 2 * (t - 4.5))))
      cv2.fillPoly(canvas, [polygon(self.outlines[self.robber])], scaled(RED, pulse), cv2.LINE_AA)
    # 0.15 - 0.6 s: a huge red 7 slams down onto the board, sending out a shockwave and shaking.
    # It then beats like a heart, and fades as the robber appears.
    slam = phase(t, 0.15, 0.6)
    shown = (1 - phase(t, 2.3, 2.6)) * min(1, slam * 3)
    if shown > 0:
      landed = max(t - 0.6, 0)
      shake = 0.05 * self.number_height * math.exp(-landed * 6) * (slam >= 1)
      offset = shake * np.float32([math.sin(t * 90), math.cos(t * 77)])
      beat = sum(math.exp(-((t - b) / 0.08) ** 2) for b in (1.3, 1.6, 2.0, 2.3))
      height = self.number_height * (2.2 - 1.2 * slam ** 2) * (1 + 0.12 * beat)
      self.number(canvas, self.centre + offset, height, shown, RED, halo=RED)
      if beat > 0.05:
        self.number(canvas, self.centre + offset, height, shown * beat * 0.6, NORMAL_LIGHT)
    wave = phase(t, 0.6, 1.3)
    if 0 < wave < 1:
      self.ring(canvas, self.centre, self.board_radius * ease_out(wave), NORMAL_LIGHT, 1 - wave, 14)
      self.ring(canvas, self.centre, self.board_radius * ease_out(wave) * 0.9, RED, 1 - wave, 24)
    self.running_robber(canvas, t)

  def robber_route(self):
    """Where the running robber goes: from its hex across the board and off the far side, in an
    arc. Returns the start, the bend and the end of the curve."""
    start = np.float32(self.robber_point)
    away = start - np.float32(self.centre)
    if np.linalg.norm(away) < self.hex_radius:  # in the middle: run off to the right
      away = np.float32([1, -0.3])
    away /= np.linalg.norm(away)
    end = np.float32(self.centre) - away * self.board_radius * 1.3
    side = np.float32([-away[1], away[0]])
    bend = (start + end) / 2 + side * self.board_radius * 0.35
    return start, bend, end

  def running_robber(self, canvas, t):
    """2.6 - 3.0 s: the robber appears on its hex in a puff of smoke and looks about. 3.0 -
    4.4 s: it runs across the board and off it in an arc, legs going, leaving puffs of dust."""
    if not 2.5 <= t <= 4.5:
      return
    start, bend, end = self.robber_route()
    def at(q):
      return (1 - q) ** 2 * start + 2 * q * (1 - q) * bend + q ** 2 * end
    size = ROBBER_SIZE * self.hex_radius
    # 2.5 - 3.0 s: the smoke, a ring of puffs bursting out round it and fading.
    smoke = phase(t, 2.5, 3.0)
    if 0 < smoke < 1:
      middle = np.float32(start) - [0, size * 0.45]
      for k in range(9):
        angle = 2 * math.pi * k / 9 + 0.4
        reach = size * (0.15 + 0.45 * ease_out(smoke))
        puff = middle + reach * np.float32([math.cos(angle), 0.8 * math.sin(angle)])
        cv2.circle(canvas, tuple(np.int32(puff)), int(size * (0.12 + 0.1 * smoke)),
                   scaled(ROBBER_SMOKE, 0.7 * (1 - smoke) ** 0.7), -1, cv2.LINE_AA)
    if t < 2.6:
      return
    run = phase(t, 3.0, 4.4)
    q = run ** 1.6  # sets off slowly, then sprints
    # Dust puffs left at its feet every 0.07 s of running, each growing and fading.
    for k in range(int(run * 20) + 1):
      age = (run - k / 20) * 1.4  # seconds
      if 0 < age < 0.35:
        cv2.circle(canvas, tuple(np.int32(at((k / 20) ** 1.6))), int(size * (0.04 + 0.3 * age)),
                   scaled(NORMAL_LIGHT, 0.45 * (1 - age / 0.35)), -1, cv2.LINE_AA)
    pop = ease_out_back(phase(t, 2.6, 2.85))
    position = at(q)
    heading = at(min(q + 0.02, 1)) - at(max(q - 0.02, 0))
    if run > 0:
      facing = 1 if heading[0] >= 0 else -1
    else:  # looks left and right before running
      facing = 1 if math.sin(2 * math.pi * 3 * (t - 2.6)) >= 0 else -1
    draw_robber(canvas, position, size * pop, facing, stride=t * 16 if run > 0 else None)


def draw_robber(canvas, feet, size, facing, stride=None):
  """The robber: a little masked ninja in the style of a cartoon, `size` pixels tall, standing
  on `feet` and facing right (1) or left (-1), seen three-quarters on. `stride` (radians,
  growing over time) sets it running, legs and arms pumping and headband tails streaming; None
  stands it ready, fists up. Drawn in light with dark outlines, as the cartoon is in ink."""
  if size < 4:
    return
  running = stride is not None
  swing = math.sin(stride) if running else 0.0
  bounce = abs(math.cos(stride)) * 0.035 if running else 0.0
  lean = 0.2 if running else 0.03
  def point(x, y):  # x forward, y up, as fractions of the height from the feet
    y += bounce
    x += lean * (y - 0.3)
    return (int(round(feet[0] + facing * x * size)), int(round(feet[1] - y * size)))
  ink = max(int(round(size * 0.014)), 1)  # outline width
  dark, back = (0, 0, 0), scaled(ROBBER_BODY, 0.6)

  def limb(points, width, colour):
    """A limb through `points`, outlined: dark first, then the light inside it."""
    points = np.int32([point(*p) for p in points])
    cv2.polylines(canvas, [points], False, dark, int(width * size) + 2 * ink, cv2.LINE_AA)
    cv2.polylines(canvas, [points], False, colour, int(width * size), cv2.LINE_AA)

  def shape(points, colour=ROBBER_BODY):
    points = np.int32([point(*p) for p in points])
    cv2.fillPoly(canvas, [points], colour, cv2.LINE_AA)
    cv2.polylines(canvas, [points], True, dark, ink, cv2.LINE_AA)

  def blob(x, y, radius, colour=ROBBER_BODY):
    centre, r = point(x, y), max(int(radius * size), 1)
    cv2.circle(canvas, centre, r + ink, dark, -1, cv2.LINE_AA)
    cv2.circle(canvas, centre, r, colour, -1, cv2.LINE_AA)

  def line(points, width=None):
    cv2.polylines(canvas, [np.int32([point(*p) for p in points])], False, dark,
                  ink if width is None else max(int(width * size), 1), cv2.LINE_AA)

  def bend(start, first, second, angle, flex):
    """The joint and end of a two-part limb from `start`: the first part `first` long at
    `angle` (radians forward of straight down), the second `second` long, turned `flex`."""
    joint = (start[0] + first * math.sin(angle), start[1] - first * math.cos(angle))
    end = (joint[0] + second * math.sin(angle - flex), joint[1] - second * math.cos(angle - flex))
    return joint, end

  def leg(sign, colour):
    """A leg in baggy trousers from the hip, with its shoe; sign 1 is the front one. Running,
    each leg swings through the stride, its knee bending most as it comes back through."""
    reach = sign * swing if running else 0.3 * sign
    hip = (0.03 * sign, 0.37)
    knee, foot = bend(hip, 0.19, 0.18, 0.75 * reach, 0.35 + 0.75 * (1 - reach) / 2)
    limb([hip, knee, foot], 0.13, colour)
    shape([(foot[0] - 0.05, foot[1] + 0.03), (foot[0] + 0.09, foot[1] + 0.02),
           (foot[0] + 0.1, foot[1] - 0.025), (foot[0] - 0.05, foot[1] - 0.025)], colour)

  def arm(sign, colour):
    """An arm in a wide sleeve, bent with its fist up; sign 1 is the front one, swinging
    against the front leg."""
    reach = -sign * swing if running else 0.4 * sign
    shoulder = (0.1 * sign, 0.55)
    elbow, fist = bend(shoulder, 0.14, 0.12, 0.9 * reach, -1.9)
    limb([shoulder, elbow, fist], 0.1, colour)
    blob(*fist, 0.055, colour)
    line([(fist[0] - 0.02, fist[1] + 0.01), (fist[0] + 0.03, fist[1] - 0.005)])  # its fingers

  # Behind it: the headband's two tails, streaming back and tapering, rippling as it runs.
  wave = stride if running else 0.0
  for k, (rise, length) in enumerate(((0.06, 0.45), (-0.08, 0.36))):
    fractions = np.linspace(0, 1, 9)
    middle = [(-0.15 - length * f, 0.85 + rise * f + 0.05 * math.sin(wave * 1.5 + 5 * f + k) * f)
              for f in fractions]
    half = [0.035 * (1 - 0.7 * f) for f in fractions]
    shape([(x, y + h) for (x, y), h in zip(middle, half)]
          + [(x, y - h) for (x, y), h in reversed(list(zip(middle, half)))])
  leg(-1, back)
  arm(-1, back)
  # The gi: broad at the shoulders, narrowing to the belt, its collar crossed over the chest.
  shape([(-0.17, 0.58), (0.16, 0.58), (0.14, 0.37), (-0.14, 0.37)])
  line([(-0.05, 0.58), (0.06, 0.42)])
  line([(0.09, 0.58), (0.02, 0.5)])
  # The belt, knotted at the front, its two ends hanging and flicking back as it runs.
  shape([(-0.145, 0.42), (0.145, 0.42), (0.145, 0.37), (-0.145, 0.37)])
  flick = 0.04 * math.sin(wave * 2) if running else 0.0
  for dx, length in ((0.0, 0.12), (0.035, 0.09)):
    shape([(0.05 + dx, 0.39), (0.03 + dx - flick, 0.39 - length), (0.06 + dx - flick, 0.39 - length),
           (0.075 + dx, 0.39)])
  blob(0.065, 0.395, 0.03)
  leg(1, ROBBER_BODY)
  arm(1, ROBBER_BODY)

  # The head: big and round, as in the cartoon.
  head, radius = (0.01, 0.76), 0.2
  blob(*head, radius)
  def across(y, curve):
    """Points across the head at height y, bowed up in the middle by `curve`."""
    half = math.sqrt(max(radius ** 2 - (y - head[1]) ** 2, 0)) - 0.005
    return [(head[0] + x, y + curve * (1 - (x / half) ** 2)) for x in np.linspace(-half, half, 9)]
  # The headband, low on the forehead, following the head round.
  shape(across(0.875, 0.02) + across(0.815, 0.02)[::-1])
  line(across(0.845, 0.02))
  # The eyes, turned the way it faces: round, with fierce brows slanting down to the middle,
  # just under the headband.
  for x in (0.03, 0.13):
    cv2.circle(canvas, point(x, 0.775), max(int(size * 0.036), 2), dark, ink, cv2.LINE_AA)
    cv2.circle(canvas, point(x + 0.012, 0.772), max(int(size * 0.017), 1), dark, -1, cv2.LINE_AA)
  line([(0.065, 0.797), (-0.02, 0.815)], 0.022)
  line([(0.1, 0.797), (0.18, 0.812)], 0.022)
  # The mask over the nose and mouth: its top edge dipping under the eyes, and a fold in it.
  line(across(0.735, -0.015))
  line([(0.02, 0.69), (0.1, 0.685), (0.15, 0.695)])
